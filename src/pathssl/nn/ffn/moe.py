"""DeepSeekMoE 型の FFN．共有エキスパート 1 個と，細粒度エキスパート E 個のうち router の得点の上位 k 個を使う．

出力は y = S(x) + route_scale × Σ_{i∈T} g_i E_i(x)（S は共有エキスパート，T は選んだ k 個，s_i は router の得点）．

- router は既定（``router="linear"``）では bias のない線形層で，E 個の得点 s を softmax で出す．
  ``router="cosine"`` は X-MoE（Chi ら，arXiv:2204.09179）の形: 幅を ``router_dim`` に落とす射影（bias なし）の出力と，
  エキスパートの埋め込み e_i をそれぞれ L2 正規化した cos を，学習する温度 τ（下限 0.05）で割って softmax にかける．
  τ は対数で持つ．埋め込みは L2 ノルム 0.1 で初期化する（原論文の値）．cosine の得点は autocast の下でも float32 で計算する．
- 重み g_i は既定（``gate_norm="none"``）では s_i そのもの（k 個の間で正規化し直さない），``gate_norm="topk"`` では
  s_i / Σ_{j∈T} s_j（初期値で和が 1 になり，出力の和は ``route_scale`` になる）．
- 負荷の均し方は既定（``balance="aux"``）では補助の損失（``load_balance_loss``）．``balance="bias"`` は補助の損失を使わない
  均し方（Wang ら，arXiv:2408.15664）: エキスパートごとの bias b（バッファ，勾配なし）を足した s + b の上位 k 個を選び，
  重みは b を足さない s から作る．b は学習のループが ``update_bias`` で更新する．補助の損失は "bias" でも計算できる．
- エキスパートと共有エキスパートは，bias のない 2 層の全結合（幅 → 中間 → 幅，GELU）．
- 振り分けは，トークンを選ばれたエキスパートの順に並べ替えてから，エキスパートごとの行列積をまとめて行う（GPU の bfloat16 では
  ``grouped_mm``，それ以外はエキスパートごとのループ）．容量の上限はなく，トークンを落とさない．

1 回の forward の文脈（この層の外から知らせる値．``RouteRecord`` に写す）は，この層の方法でだけ設定する:

- ``count_mask``: 負荷を数えるトークン（(B, N) の真偽，真が数える．None なら全部を数える）．backbone の forward の始めに
  ``pathssl.nn.ffn.forward_scope`` が ``enter_forward`` を呼び，``spec.count`` と入力のトークン列から作る．終わりに None に戻す．
- ``rows``: 入力の行がバッチのどの画像か（stochastic depth で選んだ画像は ``enter_rows`` と ``exit_rows``，Recurrent Depth で
  反復回数ごとにまとめた画像は ``set_rows``）．``rows`` があるときは，``count_mask`` は元のバッチの (B, N) で，その行を使う．
- ``iteration``: Recurrent Depth の何回目の反復か（``set_iteration``．前段・後段と，繰り返しのないモデルは 0）．

学習のための記録（``records`` を空のリストにしておくと，呼ばれるたびに 1 つ足す）．counts・probsum・entropy・tokens・topsum は
数えるトークンだけで計算する:

- ``counts``: エキスパートごとに選ばれた回数（勾配なし）．
- ``counts_all``: 全トークンで数えた，エキスパートごとに選ばれた回数（勾配なし）．
- ``probsum``: エキスパートごとの得点の和（勾配を流す．負荷の補助の損失に使う）．
- ``entropy``: トークンごとの得点のエントロピーの和（勾配なし）．
- ``tokens``: 数えたトークンの数（``count_mask`` が None なら int，そうでなければ 0 次元の Tensor．GPU を待たないため）．
- ``topsum``: 選んだ k 個の得点（``gate_norm`` で正規化する前の s）の和の，トークンの平均（勾配なし）．
- ``temp``: cosine の router の温度 τ（勾配なし．linear では None）．
- ``topi``: 選ばれた k 個の番号（``keep_topi`` が真のときだけ．全トークンの分で，形は (B, N, k)）．
- ``rows``・``iteration``: 上の文脈の値．
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor, nn

_GROUPED_MM = getattr(F, "grouped_mm", None) or getattr(torch, "_grouped_mm", None)

ROUTER_TEMP_MIN = 0.05  # cosine の router の温度の下限
ROUTER_EMB_NORM = 0.1  # cosine の router のエキスパートの埋め込みの初期の L2 ノルム
BIAS_DELTA = 1e-6  # update_bias（"error"）の分母の平滑化

_CHOICES = {"gate_norm": ("none", "topk"), "router": ("linear", "cosine"), "balance": ("aux", "bias"),
            "bias_update": ("error", "sign"), "count": ("all", "no_masked", "patches")}


@dataclass(frozen=True)
class MoESpec:
    n_experts: int = 16
    top_k: int = 3
    expert_hidden: int = 384
    shared_hidden: int = 384
    gate_norm: str = "none"  # "none" | "topk"
    route_scale: float = 1.0
    router: str = "linear"  # "linear" | "cosine"
    router_dim: int = 8  # cosine の射影の幅
    router_temp: float = 0.3  # cosine の温度 τ の初期値
    balance: str = "aux"  # "aux" | "bias"
    bias_rate: float = 1e-3
    bias_update: str = "error"  # "error" | "sign"
    bias_clip: float = 0.3  # "error" で bias を ±bias_clip で切る（0 以下なら切らない）
    bias_tolerance: float = 0.0  # c_i / c̄ が [1 − tol, 1 + tol] の中なら更新しない
    count: str = "all"  # 負荷を数えるトークン: "all" | "no_masked"（隠したパッチを除く）| "patches"（見えるパッチだけ）

    def __post_init__(self):
        for name, ok in _CHOICES.items():
            if getattr(self, name) not in ok:
                raise ValueError(f"moe.{name} は {' か '.join(ok)}: {getattr(self, name)!r}")
        if self.router == "cosine" and not self.router_temp >= ROUTER_TEMP_MIN:
            raise ValueError(f"moe.router_temp は {ROUTER_TEMP_MIN} 以上: {self.router_temp!r}")


@dataclass
class RouteRecord:
    counts: Tensor  # (E,)
    probsum: Tensor  # (E,)
    entropy: Tensor  # ()
    tokens: int | Tensor
    grad: bool  # 勾配を計算する順伝播で記録したか
    topi: Tensor | None = None  # (B, N, k)
    rows: Tensor | None = None  # (B,) バッチの中の画像の番号．None なら 0..B-1
    iteration: int = 0
    counts_all: Tensor | None = None  # (E,) 全トークンで数えた counts
    topsum: Tensor | None = None  # () 選んだ k 個の得点の和のトークン平均
    temp: Tensor | None = None  # () cosine の router の温度


def load_balance_loss(records: list[RouteRecord], n_experts: int, top_k: int) -> Tensor | None:
    """DeepSeekMoE のエキスパート単位の負荷の損失 sum_i f_i P_i（係数を掛ける前）．

    勾配を計算した順伝播の記録だけをまとめて使う．f_i は i を選んだトークンの割合の E/k 倍，P_i は i の得点の平均で，
    どちらも記録の数えたトークンだけで計算する．負荷が一様なら 1 になる．
    """
    recs = [r for r in records if r.grad]
    if not recs:
        return None
    tokens = sum(r.tokens for r in recs)
    counts = torch.stack([r.counts for r in recs]).sum(0)
    probsum = torch.stack([r.probsum for r in recs]).sum(0)
    f = counts * (n_experts / (top_k * tokens))
    p = probsum / tokens
    return (f * p).sum()


def count_mask(how: str, tokens: Tensor, mask: Tensor | None, n_prefix: int) -> Tensor | None:
    """負荷を数えるトークンの真偽 (B, P + N)（真が数える．P はパッチの前のトークンの数）．None なら全部を数える．

    "no_masked" は隠したパッチを除き，"patches" は隠したパッチと CLS・register を除く．``keep`` で残したトークン列には
    隠したパッチがないので，"no_masked" は全部を数える．
    """
    if how == "all" or (how == "no_masked" and mask is None):
        return None
    b, lead = tokens.shape[0], n_prefix
    vis = ~mask if mask is not None else torch.ones(b, tokens.shape[1] - lead, dtype=torch.bool, device=tokens.device)
    head = torch.full((b, lead), how == "no_masked", dtype=torch.bool, device=tokens.device)
    return torch.cat([head, vis.to(tokens.device)], dim=1)


def _upcast(x: Tensor) -> Tensor:
    """float32 より精度の低いものだけ float32 にする（試験の float64 はそのまま）．"""
    return x if x.dtype == torch.float64 else x.float()


class MoEFFN(nn.Module):
    tracks_rows = True  # stochastic depth で選んだ画像の番号を受け取る（``pathssl.nn.block.Block``）

    def __init__(self, dim: int, spec: MoESpec):
        super().__init__()
        self.dim = dim
        self.spec = spec
        e, h = spec.n_experts, spec.expert_hidden
        self.shared_fc1 = nn.Linear(dim, spec.shared_hidden, bias=False)
        self.shared_fc2 = nn.Linear(spec.shared_hidden, dim, bias=False)
        if spec.router == "linear":
            self.router = nn.Linear(dim, e, bias=False)
        else:
            self.router_proj = nn.Linear(dim, spec.router_dim, bias=False)
            self.router_emb = nn.Parameter(F.normalize(torch.randn(e, spec.router_dim), dim=-1) * ROUTER_EMB_NORM)
            self.router_logtemp = nn.Parameter(torch.tensor(math.log(spec.router_temp)))
        self.w1 = nn.Parameter(torch.empty(e, dim, h))
        self.w2 = nn.Parameter(torch.empty(e, h, dim))
        nn.init.trunc_normal_(self.w1, std=0.02)
        nn.init.trunc_normal_(self.w2, std=0.02)
        if spec.balance == "bias":
            self.register_buffer("bias", torch.zeros(e))
        self.records: list[RouteRecord] | None = None
        self.keep_topi = False
        # 1 回の forward の文脈（下の方法でだけ設定する）
        self._rows: Tensor | None = None
        self._iteration = 0
        self._count_mask: Tensor | None = None

    # ------------------------------------------------------------------ forward の文脈

    @property
    def rows(self) -> Tensor | None:
        return self._rows

    @property
    def iteration(self) -> int:
        return self._iteration

    @property
    def count_mask(self) -> Tensor | None:
        return self._count_mask

    def enter_forward(self, tokens: Tensor, mask: Tensor | None, n_prefix: int) -> None:
        """backbone の forward の始め: 入力のトークン列 (B, P + N, D) と隠したパッチ mask (B, N) から負荷を数えるトークンを決める．"""
        self._count_mask = count_mask(self.spec.count, tokens, mask, n_prefix)

    def exit_forward(self) -> None:
        self._count_mask = None

    def enter_rows(self, rows: Tensor) -> Tensor | None:
        """入力をバッチの画像 rows に絞る（今の行の中の番号．前の値を返す）．"""
        prev = self._rows
        self._rows = rows if prev is None else prev.index_select(0, rows)
        return prev

    def exit_rows(self, prev: Tensor | None) -> None:
        self._rows = prev

    def set_rows(self, rows: Tensor | None) -> None:
        """入力の行がバッチのどの画像か（None ならバッチの順のまま）．"""
        self._rows = rows

    def set_iteration(self, i: int) -> None:
        self._iteration = i

    def xavier_init_(self) -> None:
        """xavier の初期化でのエキスパートの重み（1 個ごとに xavier_uniform）．線形層は ``xavier_init`` が初期化する．"""
        for w in (self.w1, self.w2):
            for i in range(w.shape[0]):
                nn.init.xavier_uniform_(w.data[i])

    def router_temp(self) -> Tensor:
        """cosine の router の温度 τ（下限で切ったもの）．"""
        return _upcast(self.router_logtemp).exp().clamp_min(ROUTER_TEMP_MIN)

    def _scores(self, xf: Tensor) -> tuple[Tensor, Tensor | None]:
        """トークンごとの E 個の得点 s (T, E)（softmax の後，float32 以上）と，cosine の温度 τ（linear では None）．"""
        if self.spec.router == "linear":
            return _upcast(self.router(xf)).softmax(-1), None
        with torch.autocast(xf.device.type, enabled=False):
            z = F.normalize(F.linear(_upcast(xf), _upcast(self.router_proj.weight)), dim=-1)
            emb = F.normalize(_upcast(self.router_emb), dim=-1)
            tau = self.router_temp()
            return (z @ emb.t() / tau).softmax(-1), tau

    @torch.compiler.disable
    def _record(self, probs: Tensor, topi: Tensor, topv: Tensor, counts: Tensor, temp: Tensor | None,
                b: int, n: int) -> None:
        # torch.compile の外で動かす（記録の有無や反復の番号，数えるトークンの有無ごとにコンパイルし直さないため）
        if self.records is None:
            return
        cm = self._count_mask
        counts_all = counts.detach().float()
        with torch.no_grad():
            ent_tok = -(probs * probs.clamp_min(1e-20).log())
        if cm is None:
            probsum, tokens, cnt = probs.sum(0), b * n, counts_all
            with torch.no_grad():
                ent = ent_tok.sum()
                topsum = topv.sum() / (b * n)
        else:
            w = cm if self._rows is None else cm.index_select(0, self._rows)
            if tuple(w.shape) != (b, n):
                raise ValueError(f"count_mask の形 {tuple(w.shape)} が入力 {(b, n)} と合わない")
            w = w.reshape(-1)
            wf = w.to(probs.dtype)
            probsum = (probs * wf.unsqueeze(-1)).sum(0)
            k = topi.shape[-1]
            with torch.no_grad():
                tokens = w.sum()
                cnt = torch.zeros_like(counts).index_add_(0, topi.reshape(-1), w.long().repeat_interleave(k)).float()
                ent = (ent_tok.sum(-1) * wf).sum()
                topsum = (topv.sum(-1) * wf).sum() / tokens
        self.records.append(RouteRecord(
            counts=cnt, probsum=probsum, entropy=ent, tokens=tokens, grad=torch.is_grad_enabled(),
            topi=topi.view(b, n, -1).detach() if self.keep_topi else None, rows=self._rows, iteration=self._iteration,
            counts_all=counts_all, topsum=topsum.detach(), temp=None if temp is None else temp.detach()))

    def forward(self, x: Tensor) -> Tensor:
        b, n, c = x.shape
        t = b * n
        sp = self.spec
        e, k = sp.n_experts, sp.top_k
        xf = x.reshape(t, c)
        shared = self.shared_fc2(F.gelu(self.shared_fc1(xf)))

        probs, temp = self._scores(xf)  # (T, E)
        if sp.balance == "bias":
            # bias は選ぶときだけ足し，重みは bias のない得点から作る
            topi = (probs + self.bias.to(probs.dtype)).topk(k, dim=-1).indices
            topv = probs.gather(-1, topi)
        else:
            topv, topi = probs.topk(k, dim=-1)  # (T, k)
        flat = topi.reshape(-1)
        sorted_e, order = flat.sort(stable=True)
        # bincount は出力の大きさを決めるために GPU を待つので，足し込みで数える
        counts = torch.zeros(e, dtype=torch.long, device=flat.device).index_add_(0, flat, torch.ones_like(flat))
        ends = counts.cumsum(0)
        tok = torch.div(order, k, rounding_mode="floor")  # 並べ替えた各枠の元のトークン

        self._record(probs, topi, topv, counts, temp, b, n)

        xs = xf.index_select(0, tok)
        dtype = shared.dtype  # autocast の下では bfloat16
        if _GROUPED_MM is not None and xs.is_cuda and dtype == torch.bfloat16:
            offs = ends.to(torch.int32)
            hdn = F.gelu(_GROUPED_MM(xs.to(dtype), self.w1.to(dtype), offs=offs))
            ys = _GROUPED_MM(hdn, self.w2.to(dtype), offs=offs)
        else:
            sizes = counts.tolist()
            w1, w2 = self.w1.to(xs.dtype), self.w2.to(xs.dtype)
            outs = [F.gelu(chunk @ w1[i]) @ w2[i] for i, chunk in enumerate(xs.split(sizes)) if chunk.shape[0] > 0]
            ys = torch.cat(outs, 0) if outs else xs.new_zeros(0, c)

        inv = torch.empty_like(order)
        inv[order] = torch.arange(t * k, device=order.device)
        y = ys.index_select(0, inv).view(t, k, c)
        gate = topv / topv.sum(-1, keepdim=True) if sp.gate_norm == "topk" else topv
        if sp.route_scale != 1.0:
            gate = gate * sp.route_scale
        y = (y * gate.unsqueeze(-1).to(y.dtype)).sum(1)
        return (shared + y.to(shared.dtype)).view(b, n, c)

    @torch.no_grad()
    def update_bias(self, counts: Tensor) -> None:
        """補助の損失を使わない均し方の bias を 1 回更新する（``balance="bias"`` のときだけ）．

        ``counts`` (E,) は，数えたトークンでの，エキスパートごとの選ばれた回数（記録の ``counts`` を，更新までの順伝播と
        データ並列の全体で足したもの．足すのは呼ぶ側が行う）．c̄ を回数の平均，ε_i = c̄ − c_i として，

        - ``bias_update="error"``（Neuro-JEPA の改良）: b_i += rate × ε_i / (c̄ + δ) の後，平均を引いて ±``bias_clip`` で切る．
        - ``bias_update="sign"``（原論文）: b_i += rate × sign(ε_i)．平均を引かず，切らない．

        ``bias_tolerance`` > 0 なら，c_i / c̄ が [1 − tol, 1 + tol] の中にあるエキスパートの ε_i を 0 にする．
        """
        sp = self.spec
        if sp.balance != "bias":
            raise RuntimeError(f"update_bias は moe.balance が 'bias' のときだけ使う: {sp.balance!r}")
        c = counts.detach().to(self.bias.device, torch.float64).reshape(-1)
        if c.numel() != sp.n_experts:
            raise ValueError(f"counts の数 {c.numel()} がエキスパートの数 {sp.n_experts} と合わない")
        mean = c.mean()
        err = mean - c
        if sp.bias_tolerance > 0:
            ratio = c / mean
            inside = (ratio >= 1 - sp.bias_tolerance) & (ratio <= 1 + sp.bias_tolerance)
            err = torch.where(inside, torch.zeros_like(err), err)
        b = self.bias.to(torch.float64)
        if sp.bias_update == "error":
            b = b + sp.bias_rate * err / (mean + BIAS_DELTA)
            b = b - b.mean()
            if sp.bias_clip > 0:
                b = b.clamp(-sp.bias_clip, sp.bias_clip)
        else:
            b = b + sp.bias_rate * err.sign()
        self.bias.copy_(b)


def moe_layers(blocks) -> list[tuple[int, MoEFFN]]:
    """ブロックの列のうち FFN が MoE のもの（ブロックの番号，FFN）．"""
    return [(i, b.ffn) for i, b in enumerate(blocks) if isinstance(b.ffn, MoEFFN)]


def route_records(blocks) -> list[tuple[int, list[RouteRecord] | None]]:
    """ブロックの列の MoE の層の記録（ブロックの番号，記録の列）．"""
    return [(i, m.records) for i, m in moe_layers(blocks)]


def set_route_recording(blocks, on: bool, keep_topi: bool = False) -> None:
    """ブロックの列の MoE の層の記録を始める（on）か止める．"""
    for _, m in moe_layers(blocks):
        m.records = [] if on else None
        m.keep_topi = keep_topi
