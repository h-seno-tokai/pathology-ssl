"""Recurrent Depth（Geiping ら，arXiv:2502.05171）: 繰り返しの設定，反復回数・初期状態の引き方，backbone（``RecurrentViT``）．

ブロックを前段・共有・後段に分け，共有ブロックを r 回繰り返す．前段の出力を e，共有ブロックを R とすると，

    s_0 ~ N(0, 2/5 I) を 3σ で切ったもの，  s_i = n_c(R(A[s_{i-1}; e]))  (i = 1, ..., r)

で状態を更新し，s_r を後段に通す．A（2D → D，bias なし）と n_c（LayerNorm）は反復の間で共有する．
r は画像ごとに対数正規ポアソン分布 τ ~ N(log r̄ − σ²/2, σ)，r ~ Poisson(e^τ) + 1 から引く（r̄ = 1 なら平均 2）．
逆伝播は最後の ``backprop_iters`` 回だけで行い，それより前の反復は勾配を計算しない（途中の値を残さない）．
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from pathssl.backbone.vit import ViT, ViTSpec
from pathssl.nn.ffn.moe import moe_layers
from pathssl.nn.norm import LN_EPS


@dataclass(frozen=True)
class RecurrentSpec:
    prelude: int = 3
    core: int = 6
    coda: int = 3
    r_bar: float = 1.0
    sigma: float = 0.5
    max_iters: int = 16
    backprop_iters: int = 2
    init_var: float = 0.4  # s_0 の分散（2/5）


def sample_iterations(n: int, spec: RecurrentSpec, generator: torch.Generator | None = None,
                      device: torch.device | str = "cpu") -> Tensor:
    """反復回数を n 個引く（1 以上 ``max_iters`` 以下の整数，int64）．"""
    mu = math.log(spec.r_bar) - spec.sigma ** 2 / 2
    tau = torch.randn(n, generator=generator, device=device) * spec.sigma + mu
    r = torch.poisson(tau.exp(), generator=generator) + 1
    return r.clamp_(max=spec.max_iters).long()


def initial_state(shape: tuple[int, ...], spec: RecurrentSpec, *, device, dtype=torch.float32,
                  generator: torch.Generator | None = None) -> Tensor:
    """s_0: 分散 ``init_var`` の正規分布を 3σ で切ったもの．"""
    std = math.sqrt(spec.init_var)
    s0 = torch.empty(shape, device=device, dtype=dtype)
    torch.nn.init.trunc_normal_(s0, mean=0.0, std=std, a=-3 * std, b=3 * std, generator=generator)
    return s0


class RecurrentViT(ViT):
    """Recurrent Depth の backbone．ブロックの通し方（``_run``）だけを ViT から差し替える（重みのキーと作る順は ViT と
    同じで，共有ブロックの繰り返しの部品 ``adapter`` と ``state_norm`` をブロックと最後の正規化の間に足す）．

    反復回数は ``forward(iters=...)`` に整数か画像ごとの整数の列で与え（None なら round(r̄ + 1)），列なら同じ回数の画像を
    まとめて処理する．``layers`` は使えない．
    - ``state_generator``: 初期状態 s_0 を引く乱数（None なら既定の乱数）．
    - ``rd_stats``: None でなければ，順伝播のたびに反復ごとの状態の変化の大きさとパッチどうしの cos を足す（診断）．
    """

    supports_recurrent = True

    def __init__(self, spec: ViTSpec):
        if spec.recurrent is None:
            raise ValueError("RecurrentViT には spec.recurrent が要る")
        if not spec.cls_token:
            raise NotImplementedError("CLS を持たない（capi の）backbone は Recurrent Depth に対応していない")
        if spec.drop_path:
            raise NotImplementedError("stochastic depth は Recurrent Depth に対応していない")
        super().__init__(spec)
        self.rd_stats: list[dict] | None = None
        self.state_generator: torch.Generator | None = None

    # ---------------------------------------------------------------- 手法が使う口
    def set_state_generator(self, g: torch.Generator | None) -> None:
        """初期状態 s_0 を引く乱数（None なら既定の乱数）．"""
        self.state_generator = g

    def start_diagnostics(self, on: bool) -> None:
        """順伝播の診断（反復ごとの状態の変化とパッチどうしの cos）を記録し始める（on が偽なら記録しない）．"""
        self.rd_stats = [] if on else None

    def take_diagnostics(self) -> list[dict] | None:
        """記録した診断を返し，記録をやめる．"""
        rd, self.rd_stats = self.rd_stats, None
        return rd

    def _build_extra(self) -> None:
        rec, d = self.spec.recurrent, self.spec.width
        if rec.prelude + rec.core + rec.coda != self.spec.depth:
            raise ValueError("前段＋共有＋後段のブロック数が depth と合わない")
        self.adapter = nn.Linear(2 * d, d, bias=False)
        self.state_norm = nn.LayerNorm(d, eps=LN_EPS)

    def _checkpoint_order(self) -> list[int]:
        """繰り返す共有ブロックから選ぶ．"""
        rec = self.spec.recurrent
        order = list(range(self.spec.depth))
        core = list(range(rec.prelude, rec.prelude + rec.core))
        return core + [i for i in order if i not in core]

    def _taps(self, layers):
        if layers is not None:
            raise NotImplementedError("Recurrent Depth では layers を使えない")
        return None, None

    def _core_moe(self):
        rec = self.spec.recurrent
        return [m for _, m in moe_layers(self.blocks[rec.prelude:rec.prelude + rec.core])]

    def _core(self, e: Tensor, iters: int) -> Tensor:
        """共有ブロックを iters 回繰り返した最後の状態．最後の ``backprop_iters`` 回だけ勾配を計算する．"""
        rec = self.spec.recurrent
        core_ids = range(rec.prelude, rec.prelude + rec.core)
        core_moe = self._core_moe()
        s = initial_state(tuple(e.shape), rec, device=e.device, dtype=e.dtype, generator=self.state_generator)
        stats = self.rd_stats
        for i in range(iters):
            track = torch.is_grad_enabled() and i >= iters - rec.backprop_iters
            for m in core_moe:
                m.set_iteration(i + 1)
            with torch.set_grad_enabled(track):
                prev = s
                # autocast の下でも，ほかのブロックと同じく残差の流れを float32 にそろえる
                z = self.adapter(torch.cat([s, e.to(s.dtype)], dim=-1)).to(s.dtype)
                for j in core_ids:
                    z = self._blk(j, z)
                s = self.state_norm(z)
                if stats is not None:
                    with torch.no_grad():
                        change = (s - prev).float().flatten(1).norm(dim=1) / s.float().flatten(1).norm(dim=1)
                        stats.append({"iter": i + 1, "change": change.sum(), "n": s.shape[0]})
        for m in core_moe:
            m.set_iteration(0)
        if stats is not None:
            with torch.no_grad():
                p = F.normalize(s[: min(32, s.shape[0]), self.spec.n_prefix:].float(), dim=-1)
                cos = (p @ p.transpose(1, 2)).mean(dim=(1, 2))
                stats.append({"iter": iters, "patch_cos": cos.sum(), "n": p.shape[0]})
        return s

    def _core_variable(self, e: Tensor, iters: Tensor) -> Tensor:
        """画像ごとに反復回数が違うときの共有ブロックの繰り返し．

        画像を反復回数の多い順に並べ，i 回目の反復では，まだ反復の残る画像（先頭の n_i 枚）だけを通す．
        そのうち，まだ最後の ``backprop_iters`` 回に入っていない画像（先頭の m_i 枚）は勾配を計算せずに通す．
        反復を終えた画像の状態はそのまま残し，最後に元の順に戻す．画像ごとに見れば ``_core`` と同じ計算である．
        """
        rec = self.spec.recurrent
        core_ids = range(rec.prelude, rec.prelude + rec.core)
        core_moe = self._core_moe()
        r_sorted, perm = torch.sort(iters, descending=True, stable=True)
        r_host = r_sorted.tolist()
        e = e.index_select(0, perm)
        s = initial_state(tuple(e.shape), rec, device=e.device, dtype=e.dtype, generator=self.state_generator)
        stats = self.rd_stats
        k = rec.backprop_iters
        grad = torch.is_grad_enabled()
        for i in range(1, r_host[0] + 1):
            n_act = sum(1 for r in r_host if r >= i)
            n_ng = sum(1 for r in r_host if r >= i + k) if grad else n_act
            parts = []
            for a, b, track in ((0, n_ng, False), (n_ng, n_act, True)):
                if b <= a:
                    continue
                for m in core_moe:
                    m.set_iteration(i)
                    m.set_rows(perm[a:b])
                with torch.set_grad_enabled(track):
                    z = self.adapter(torch.cat([s[a:b], e[a:b].to(s.dtype)], dim=-1)).to(s.dtype)
                    for j in core_ids:
                        z = self._blk(j, z)
                    parts.append(self.state_norm(z))
            new = torch.cat(parts) if len(parts) > 1 else parts[0]
            if stats is not None:
                with torch.no_grad():
                    prev = s[:n_act]
                    change = (new - prev).float().flatten(1).norm(dim=1) / new.float().flatten(1).norm(dim=1)
                    stats.append({"iter": i, "change": change.sum(), "n": n_act})
            s = torch.cat([new, s[n_act:]]) if n_act < s.shape[0] else new
        for m in core_moe:
            m.set_iteration(0)
            m.set_rows(None)
        if stats is not None:
            with torch.no_grad():
                p = F.normalize(s[: min(32, s.shape[0]), self.spec.n_prefix:].float(), dim=-1)
                cos = (p @ p.transpose(1, 2)).mean(dim=(1, 2))
                stats.append({"iter": r_host[0], "patch_cos": cos.sum(), "n": p.shape[0]})
        inv = torch.empty_like(perm)
        inv[perm] = torch.arange(perm.numel(), device=perm.device)
        return s.index_select(0, inv)

    def _run(self, x: Tensor, iters: int | Tensor | None, taps=None, rope=None) -> Tensor:
        """前段と後段はバッチ全体で通し，共有ブロックを繰り返す．"""
        rec = self.spec.recurrent
        if iters is None or isinstance(iters, int):
            iters = int(iters) if iters is not None else round(rec.r_bar + 1)
        else:
            iters = iters.to(x.device)
        for i in range(rec.prelude):
            x = self._blk(i, x)
        if isinstance(iters, int):
            s = self._core(x, iters)
        else:
            s = self._core_variable(x, iters)
        x = s
        for i in range(rec.prelude + rec.core, len(self.blocks)):
            x = self._blk(i, x)
        return x
