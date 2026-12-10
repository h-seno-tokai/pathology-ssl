"""I-JEPA の系譜の損失．潜在の回帰（I-JEPA，V-JEPA 2.1），VICReg の分散と共分散の項（C-JEPA），
backbone の表現の平均と共分散にかける SACReg（λ-JEPA），オンラインのクラスタリングとクラスタの予測（CAPI）．

``per_image=True`` の損失は，先頭の軸（画像）ごとの値 (B,) を返し，倍率やがん種ごとの内訳の記録にも使う．
"""

from __future__ import annotations


import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch import Tensor, nn

from pathssl.nn.norm import LN_EPS
from pathssl.ssl.losses import soft_cross_entropy


def _distributed() -> bool:
    return dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1


def _all_sum(x: Tensor) -> Tensor:
    if _distributed():
        dist.all_reduce(x)
    return x


def _gather(z: Tensor) -> Tensor:
    """全 GPU の z を先頭の軸で連結する（勾配も各 GPU に戻る）．"""
    if not _distributed():
        return z
    from torch.distributed._functional_collectives import all_gather_tensor_autograd

    return all_gather_tensor_autograd(z, gather_dim=0, group=dist.group.WORLD)


# ---------------------------------------------------------------------- 潜在の回帰


def latent_regression_loss(pred: Tensor, target: Tensor, kind: str = "l2", n_layers: int = 1,
                           per_image: bool = False) -> Tensor:
    """予測 pred と目標 target（同じ形 (B, ..., D × n_layers)）の回帰の損失．

    目標は，最後の次元を n_layers 個（深い層の監督の層ごと）に分け，それぞれにパラメータのない LayerNorm をかけて使う
    （勾配は流さない）．"l2" は二乗誤差，"l1" は絶対誤差の，全要素（層と次元を含む）の平均．
    per_image なら先頭の軸ごとの平均 (B,)．
    """
    if kind not in ("l1", "l2"):
        raise ValueError(f"kind は l1 か l2: {kind!r}")
    if pred.shape != target.shape:
        raise ValueError(f"予測と目標の形が違う: {tuple(pred.shape)} と {tuple(target.shape)}")
    if pred.shape[-1] % n_layers:
        raise ValueError(f"最後の次元 {pred.shape[-1]} を n_layers = {n_layers} に分けられない")
    d = pred.shape[-1] // n_layers
    with torch.no_grad():
        t = F.layer_norm(target.detach().float().unflatten(-1, (n_layers, d)), (d,), eps=LN_EPS)
    diff = pred.float().unflatten(-1, (n_layers, d)) - t
    err = diff.square() if kind == "l2" else diff.abs()
    return err.flatten(1).mean(1) if per_image else err.mean()


# ---------------------------------------------------------------------- VICReg（C-JEPA）


def variance_covariance_loss(z: Tensor, gamma: float = 1.0, eps: float = 1e-4,
                             gather: bool = True) -> tuple[Tensor, Tensor]:
    """VICReg の分散の項と共分散の項（C-JEPA）．z (..., D) の最後の次元より前の軸をまとめた行を標本とみる．

    分散の項は (1/D) Σ_j max(0, γ − sqrt(Var(z_j) + ε))，共分散の項は (1/D) Σ_{i≠j} C_ij²（分散と共分散は n − 1 で割る）．
    gather なら，データ並列では全 GPU のバッチを集めて計算する（勾配も各 GPU に戻る）．偽なら GPU ごとのバッチで計算する
    （標本の数が GPU の枚数によらない）．
    """
    z = z.float().reshape(-1, z.shape[-1])
    if gather:
        z = _gather(z)
    n, d = z.shape
    z = z - z.mean(0)
    var = z.square().sum(0) / (n - 1)
    v = F.relu(gamma - torch.sqrt(var + eps)).mean()
    cov = (z.T @ z) / (n - 1)
    c = (cov.square().sum() - cov.diagonal().square().sum()) / d
    return v, c


# ---------------------------------------------------------------------- SACReg（λ-JEPA）


def gather_rows(z: Tensor) -> Tensor:
    """全 GPU の z を先頭の軸で連結する（勾配も各 GPU に戻る）．データ並列でなければ z のまま．"""
    return _gather(z)


def random_slice(dim: int, dim_proj: int, seed: int) -> Tensor:
    """列が正規直交な dim × dim_proj の無作為の射影 U（ガウス行列の薄い QR）．CPU の乱数と float64 の QR で作るので，
    種が同じなら GPU の種類や枚数によらず同じ行列になる．"""
    if not 0 < dim_proj <= dim:
        raise ValueError(f"射影の次元 {dim_proj} は 1 以上 {dim} 以下")
    g = torch.Generator().manual_seed(seed)
    q, _ = torch.linalg.qr(torch.randn(dim, dim_proj, generator=g, dtype=torch.float64))
    return q.float()


def sacreg_loss(h: Tensor, proj: Tensor, eps: float = 1e-4) -> Tensor:
    """SACReg（λ-JEPA，arXiv 2609.35288 の定義 def:nonlinear-encoder-regulariser を，付録の Slicing の形で射影したもの）．

    R = (1 / (2d')) [ ‖μ‖² + tr Σ − log det(Σ + εI) − d' ]．μ と Σ は射影した表現 Uᵀh のバッチの平均と，中心化した共分散
    （1/B で割る）．h (B, D) は 1 回の forward の全 GPU の分を集めたもの（``gather_rows``），proj は U (D, d')．
    最小は μ = 0，Σ = (1 − ε)I で，ε = 0 なら Σ = I で 0．autocast を切り，float32 で計算する．
    """
    with torch.autocast(h.device.type, enabled=False):
        z = h.float() @ proj.to(h.device, torch.float32)
        b, d = z.shape
        if b < 2:
            raise ValueError("SACReg には 2 枚以上が要る")
        mu = z.mean(0)
        zc = z - mu
        cov = zc.T @ zc / b
        eye = torch.eye(d, device=z.device, dtype=z.dtype)
        logdet = torch.linalg.slogdet(cov + eps * eye).logabsdet
        return (mu.square().sum() + cov.diagonal().sum() - logdet - d) / (2 * d)


# ---------------------------------------------------------------------- CAPI


class OnlineClustering(nn.Module):
    """CAPI のオンラインのクラスタリング．teacher のパッチの出力から，予測の目標となるクラスタへの割り当てを作る．

    トークン x の logit は l = C x / ||x|| + b（論文の式 1 に，公開コードと同じく bias を足す．重心の行列 C (K, dim) は
    正規化しない．初期値も公開コードと同じく標準正規）．``unit_centroids`` なら C の各行を長さ 1 にして使い
    （l = cos + b．勾配は正規化を通して C に戻す），さらに初期化の直後と optimizer の更新の直後に C を長さ 1 に書き戻す
    （``renormalize_``．SwAV の形），既定は公開コードの形．
    割り当ては exp(l / temp_teacher) に，パッチの位置ごとに（同じ位置の全 GPU の B 個のトークンの中で）
    Sinkhorn-Knopp を sinkhorn_iters 回かけて作る（勾配なし）．各回は，バッチの方向の正規化（位置とクラスタの組ごとに
    トークンの和を 1）の後に，クラスタの方向の正規化（トークンごとに和を 1）．位置ごとにかけるので，位置とクラスタの
    同時分布がほぼ一様になり，割り当てが位置の情報を持たない（位置の崩壊を防ぐ）．
    重心は，softmax(l / temp_student) と割り当てとの交差エントロピーで学習する（式 5．teacher のトークンは detach し，
    勾配は C と b だけに流れる）．

    ``assign_grouped`` は位置の組ごとの Sinkhorn-Knopp: 位置を同じ数ずつの組に分け，組ごとに，その組の位置の全トークン
    （1 回の更新の全画像，全 GPU）をまとめて均す．組が位置 1 つずつなら ``assign`` と同じ位置ごとの方法，組が 1 つなら
    バッチの全トークンをまとめて均す標準の方法になる．表は組ごとに順に作り，メモリを 1 組分に抑える．

    ``assign_grouped`` の計算の型と融合（``assign`` と ``sinkhorn`` は常に float32）:
    - dtype が float32 で compile が偽（既定）なら，logit と Sinkhorn-Knopp を float32 で計算し，重心の損失の勾配は autograd で作る．
    - それ以外は ``_cluster_group`` で計算する: logit の行列の積と Sinkhorn-Knopp を dtype（bfloat16 なら CAPI の公開コードと
      同じ精度．CAPI は head を bfloat16 で計算し，Sinkhorn-Knopp を入力の型のまま行う）で，交差エントロピーとその勾配を
      float32 で計算し，C と b の勾配は式から直接作る（autograd を通さない）．compile なら組 1 つ分の計算を torch.compile で
      融合する（組の形はどれも同じなので，コンパイルは最初の 1 回だけ）．
    """

    def __init__(self, dim: int = 384, n_clusters: int = 4096, temp_teacher: float = 0.06, temp_student: float = 0.12,
                 sinkhorn_iters: int = 3, dtype: torch.dtype | str = torch.float32, compile: bool = False,
                 unit_centroids: bool = False):
        super().__init__()
        self.unit_centroids = bool(unit_centroids)
        self.temp_teacher = temp_teacher
        self.temp_student = temp_student
        self.sinkhorn_iters = sinkhorn_iters
        self.dtype = getattr(torch, dtype) if isinstance(dtype, str) else dtype
        if self.dtype not in (torch.float32, torch.bfloat16):
            raise ValueError(f"クラスタリングの計算の型は float32 か bfloat16: {dtype}")
        self.compile = bool(compile)
        self.centroids = nn.Parameter(torch.empty(n_clusters, dim))
        self.bias = nn.Parameter(torch.zeros(n_clusters))
        nn.init.normal_(self.centroids, std=1.0)
        if self.unit_centroids:
            self.renormalize_()

    @torch.no_grad()
    def renormalize_(self) -> None:
        """``unit_centroids`` の C の各行を長さ 1 にしてその場で書き戻す（SwAV の形．初期化の直後と，optimizer の更新の直後に
        手法が呼ぶ．乱数を使わない．データ並列では C の勾配を平均してから同じ更新をするので，全 GPU で同じ値になる）．"""
        if self.unit_centroids:
            self.centroids.copy_(F.normalize(self.centroids.float(), dim=-1).to(self.centroids.dtype))

    @torch.no_grad()
    def sinkhorn(self, logits: Tensor) -> Tensor:
        """logit (B, N, K) から，位置ごとの Sinkhorn-Knopp の割り当て (B, N, K)（トークンごとに和が 1）．"""
        q = logits.float() / self.temp_teacher
        # 指数が溢れないよう，位置とクラスタの組ごとに全 GPU のバッチの最大を引き，50 を足す（公開コードと同じ．
        # 最初の正規化で消える定数で，50 は小さい値が 0 に潰れにくくするための余白）．一時配列を作らないよう，その場で計算する
        m = q.amax(0, keepdim=True)
        if _distributed():
            dist.all_reduce(m, op=dist.ReduceOp.MAX)
        q.sub_(m).add_(50.0).exp_()
        for _ in range(self.sinkhorn_iters):
            q /= _all_sum(q.sum(0, keepdim=True)).clamp_min(1e-30)
            q /= q.sum(-1, keepdim=True).clamp_min(1e-30)
        return q if self.sinkhorn_iters else q / q.sum(-1, keepdim=True)

    def used_centroids(self) -> Tensor:
        """logit に使う重心の行列 (K, dim)（float32）: 既定は C そのもの，``unit_centroids`` なら各行を長さ 1 にした C / ||C||
        （勾配は正規化を通って C に流れる）．"""
        c = self.centroids.float()
        return F.normalize(c, dim=-1) if self.unit_centroids else c

    def logits(self, tokens: Tensor) -> Tensor:
        """トークン (..., dim) の logit (..., K)．``unit_centroids`` なら cos（x と C_k のなす角）＋ b．"""
        return F.normalize(tokens.float(), dim=-1) @ self.used_centroids().T + self.bias.float()

    def assign(self, tokens: Tensor) -> tuple[Tensor, Tensor]:
        """teacher のパッチの出力 tokens (B, N, dim) の割り当て (B, N, K) と，重心の損失（このバッチのトークンの平均）．"""
        with torch.autocast(tokens.device.type, enabled=False):
            logits = self.logits(tokens.detach())
            q = self.sinkhorn(logits.detach())
            k = logits.shape[-1]
            loss = soft_cross_entropy(logits.reshape(-1, k), q.reshape(-1, k), self.temp_student).mean()
        return q, loss

    def assign_grouped(self, tokens: Tensor, groups: Tensor, query: Tensor, stats: bool = False,
                       generator: torch.Generator | None = None, labels: bool = False) -> dict[str, Tensor]:
        """位置の組ごとの Sinkhorn-Knopp の割り当てを，予測する位置の分だけ返し，重心の損失の勾配を C と b に足し込む．

        - tokens: teacher のパッチの出力 (M, N, dim)（この GPU の，1 回の更新の全画像．勾配は流さない）．
        - groups: (G, P) の位置の番号（0..N-1 をちょうど 1 回ずつ含む．全画像・全 GPU で同じものを渡す）．
        - query: (M, Q) の予測する位置の番号．

        組ごとに，その組の M × P 個のトークン（データ並列では全 GPU の分）をまとめて Sinkhorn-Knopp で均し，同じトークンで
        重心の損失（softmax(l / temp_student) と割り当ての交差エントロピー）を計算して，この GPU の M × N 個のトークンの平均に
        なるように重みを付けて逆伝播する（組をまとめて一度に計算した場合と同じ勾配．データ並列での GPU の間の平均は呼ぶ側）．
        データ並列では，すべての GPU が同じ groups で呼ぶこと．

        返す辞書: ``targets`` (M, Q, K)（型はクラスタリングの計算の型），``loss``（重心の損失．この GPU のトークンの平均．勾配なし）．
        stats なら，``clusters_used``（この GPU のトークンで argmax に一度でも選ばれたクラスタの数）と，
        ``pos_mi``・``pos_mi_shuffled``（``position_information`` と同じ量．全 GPU の和．並べ替えの乱数は generator から引く）．
        labels なら，``labels``（(M, N)．全位置の割り当ての argmax．``clusters_used`` と同じく，目標の型に丸める前の値の argmax）．
        """
        m, n, _ = tokens.shape
        g, p = groups.shape
        if g * p != n:
            raise ValueError(f"位置の組 {tuple(groups.shape)} が位置の数 {n} と合わない")
        k = self.centroids.shape[0]
        dev = tokens.device
        groups = groups.to(dev)
        group_of = torch.empty(n, dtype=torch.long, device=dev)
        group_of[groups.reshape(-1)] = torch.arange(g, device=dev).repeat_interleave(p)
        slot = torch.empty(n, dtype=torch.long, device=dev)  # 位置の，組の中の番号
        slot[groups.reshape(-1)] = torch.arange(p, device=dev).repeat(g)
        q_group, q_slot = group_of[query], slot[query]
        fast = self.dtype != torch.float32 or self.compile
        targets = torch.zeros(m, query.shape[1], k, dtype=self.dtype if fast else torch.float32, device=dev)
        # 予測する位置を組ごとに並べ，組ごとにその分だけ割り当てを写す（同期は組の大きさを読む 1 回）
        nq = query.shape[1]
        order = q_group.reshape(-1).argsort(stable=True)
        counts = torch.bincount(q_group.reshape(-1), minlength=g).tolist()
        sel_img, sel_col = (order // nq).split(counts), (order % nq).split(counts)
        loss = torch.zeros((), dtype=torch.float32, device=dev)
        if labels:
            lab = torch.empty(m, n, dtype=torch.long, device=dev)
        if stats:
            used = torch.zeros(k, dtype=torch.bool, device=dev)
            sums = torch.zeros(n, k, dtype=torch.float32, device=dev)
            shuf = torch.zeros(n, k, dtype=torch.float32, device=dev)
            # 画像ごとの位置の並べ替え（position_information と同じく，並べ替えた位置 i に元の位置 perm[i] の割り当てを置く）
            perm = torch.rand(m, n, generator=generator, device=dev).argsort(1)
            dest = torch.empty_like(perm).scatter_(1, perm, torch.arange(n, device=dev).expand(m, -1))
        if fast:
            need_grad = torch.is_grad_enabled() and (self.centroids.requires_grad or self.bias.requires_grad)
            fn = _cluster_group_compiled() if self.compile else _cluster_group
            # 使う重心: 既定は C（そのまま渡す），unit_centroids なら C / ||C||（float32．勾配は最後に正規化を通して C に戻す）
            cen = (F.normalize(self.centroids.detach().float(), dim=-1) if self.unit_centroids
                   else self.centroids.detach())
            if need_grad:
                g_c = torch.zeros_like(self.centroids, dtype=torch.float32)
                g_b = torch.zeros_like(self.bias, dtype=torch.float32)
        for gi in range(g):
            pos = groups[gi]
            r = None  # 速い方法では q = s / r（r は行の和）．既定の方法では q そのもの
            if fast:
                with torch.no_grad(), torch.autocast(dev.type, enabled=False):
                    q, r, part, gc, gb = fn(tokens.detach(), pos, cen, self.bias.detach(),
                                            self.temp_teacher, self.temp_student, self.sinkhorn_iters, self.dtype,
                                            _distributed(), need_grad, None if self.compile else _CE_CHUNK)
                    loss += part / (m * n)
                    if need_grad:
                        g_c += gc
                        g_b += gb
                    del gc, gb
            else:
                with torch.autocast(dev.type, enabled=False):
                    logits = self.logits(tokens[:, pos].detach())  # (M, P, K)．勾配は C と b に流れる
                    q = self.sinkhorn(logits.detach().reshape(m * p, 1, k)).view(m, p, k)
                    part = soft_cross_entropy(logits.reshape(-1, k), q.reshape(-1, k), self.temp_student).sum() / (m * n)
                if part.requires_grad:
                    part.backward()
                loss += part.detach()
                del logits
            ii, jj = sel_img[gi], sel_col[gi]
            sl = q_slot[ii, jj]
            val = q[ii, sl]
            targets[ii, jj] = val if r is None else (val.float() / r[ii, sl]).to(targets.dtype)
            if labels:
                lab[:, pos] = q.argmax(-1)
            if stats:
                used |= torch.zeros(k, dtype=torch.long, device=dev).index_add_(
                    0, q.argmax(-1).reshape(-1), torch.ones(m * p, dtype=torch.long, device=dev)) > 0
                if r is None:
                    sums.index_add_(0, pos, q.sum(0))
                    shuf.index_add_(0, dest[:, pos].reshape(-1), q.reshape(-1, k))
                else:  # float32 の q を，画像を分けて小さく作る
                    step = max(1, 2 ** 28 // (p * k * 4))
                    for a in range(0, m, step):
                        qc = q[a:a + step].float() / r[a:a + step]
                        sums.index_add_(0, pos, qc.sum(0))
                        shuf.index_add_(0, dest[a:a + step, pos].reshape(-1), qc.reshape(-1, k))
                        del qc
            del q, r
        if fast and need_grad:
            if self.unit_centroids:
                # 正規化の微分: ∂L/∂C = (g − (g·ĉ) ĉ) / ||C||（g は C / ||C|| での勾配，ĉ = C / ||C||．行ごと）
                norm = self.centroids.detach().float().norm(dim=-1, keepdim=True).clamp_min(1e-12)
                g_c = (g_c - (g_c * cen).sum(-1, keepdim=True) * cen) / norm
            for prm, gr in ((self.centroids, g_c), (self.bias, g_b)):
                gr /= m * n
                if prm.grad is None:
                    prm.grad = gr
                else:
                    prm.grad += gr
        out = {"targets": targets, "loss": loss}
        if labels:
            out["labels"] = lab
        if stats:
            both = _all_sum(torch.stack([sums, shuf]))
            out.update(clusters_used=used.sum().float(), pos_mi=_position_mi(both[0]), pos_mi_shuffled=_position_mi(both[1]))
        return out


# exp の前に足す余白（型ごと．CAPI の公開コードと同じ値．float16 は exp(11) で溢れるので 0）
_EXP_MARGIN = {torch.float16: 0.0}
_EXP_MARGIN_DEFAULT = 50.0
_CE_CHUNK = 8192  # コンパイルしないときの，交差エントロピーの float32 の一時配列の行数


def _reduce(x: Tensor, op: str, distributed: bool) -> Tensor:
    """全 GPU での和か最大（入力の型のまま．CAPI と同じ）．関数の形の通信を使い，torch.compile のグラフにも入る．"""
    if not distributed:
        return x
    from torch.distributed._functional_collectives import all_reduce

    return all_reduce(x, op, dist.group.WORLD)


def sinkhorn_knopp(s: Tensor, iters: int, distributed: bool = False, last_row: bool = True) -> Tensor:
    """logit を温度で割った s (T, K) の Sinkhorn-Knopp の割り当て (T, K)（トークンごとに和が 1．s の型のまま計算し，
    s を書き換える）．各回は，トークンの方向（データ並列では全 GPU のトークン）の正規化の後に，クラスタの方向の正規化．
    last_row が偽なら，最後のクラスタの方向の正規化（トークンごとに和を 1 にする）を省いて返す（呼ぶ側で行の和で割る）．

    溢れの防ぎ方は CAPI の公開コードと同じ: クラスタごとに全 GPU のトークンの最大を引き，型ごとの余白（float32 と
    bfloat16 は 50）を足してから exp をとる（最初の正規化で消える定数）．
    """
    shift = _reduce(s.amax(0, keepdim=True), "max", distributed)
    s = s.add_(_EXP_MARGIN.get(s.dtype, _EXP_MARGIN_DEFAULT) - shift).exp_()
    for i in range(iters):
        s = s.div_(_reduce(s.sum(0, keepdim=True), "sum", distributed).clamp_min(1e-30))
        if last_row or i < iters - 1:
            s = s.div_(s.sum(-1, keepdim=True).clamp_min(1e-30))
    if not last_row or iters:
        return s
    return s.div_(s.sum(-1, keepdim=True))


def _cluster_group(tokens: Tensor, pos: Tensor, centroids: Tensor, bias: Tensor, temp_teacher: float,
                   temp_student: float, iters: int, dtype: torch.dtype, distributed: bool, need_grad: bool,
                   chunk: int | None) -> tuple[Tensor, Tensor, Tensor, Tensor | None, Tensor | None]:
    """位置の組 1 つの割り当てと重心の損失（勾配なしで呼ぶ）．

    tokens (M, N, dim) の位置 pos (P,) のトークンの logit l = C x / ||x|| + b を dtype で計算し（bfloat16 なら行列の積の
    出力も bfloat16），l / temp_teacher に Sinkhorn-Knopp を dtype のままかけて割り当て q (M, P, K) を作る．
    q は最後のクラスタの方向の正規化の前の s と，その行の和 r (M, P, 1)（float32）で返す（q = s / r．q を書き出す 1 回分の
    読み書きを省く）．
    重心の損失は softmax(l / temp_student) と q の交差エントロピーで，float32 で計算する．返すのは (s，r，損失の M × P 個の和，
    C の勾配の和 (K, dim)，b の勾配の和 (K,))（勾配は need_grad のときだけ．float32）．
    logit の勾配は (softmax(l / temp_student) − q) / temp_student（Σ q = 1．``soft_cross_entropy`` と同じ式）で，
    dtype に丸めて行列の積で C に戻す（autograd で dtype の logit を逆伝播した場合と同じ精度）．
    chunk は交差エントロピーを計算する行の数（None なら一度に．コンパイルすると float32 の一時配列は作られない）．
    """
    m, p, k = tokens.shape[0], pos.shape[0], centroids.shape[0]
    x = F.normalize(tokens[:, pos].float(), dim=-1).reshape(m * p, -1).to(dtype)
    logits = F.linear(x, centroids.to(dtype), bias.to(dtype))  # (M P, K)
    s = sinkhorn_knopp(logits / temp_teacher, iters, distributed, last_row=False)
    r = s.sum(-1, keepdim=True, dtype=torch.float32).clamp_min(1e-30)
    rows = m * p
    step = rows if chunk is None else chunk
    loss = torch.zeros((), dtype=torch.float32, device=tokens.device)
    grad = torch.empty_like(logits) if need_grad else None
    for a in range(0, rows, step):
        lx = logits[a:a + step].float() / temp_student
        sf, rr = s[a:a + step].float(), r[a:a + step]
        # logsumexp を最大と指数の和に分けて書き，Σ q l を Σ s l / r と書く（inductor が行の和 r と一緒に 1 回の読みで求める形）
        mx = lx.amax(-1, keepdim=True)
        lse = mx + (lx - mx).exp().sum(-1, keepdim=True).log()
        loss = loss + (lse - (sf * lx).sum(-1, keepdim=True) / rr).sum()
        if grad is not None:
            grad[a:a + step] = ((lx - lse).exp() - sf / rr) / temp_student
    g_c = g_b = None
    if grad is not None:
        g_c = (grad.T @ x).float()
        g_b = grad.sum(0, dtype=torch.float32)
    return s.view(m, p, k), r.view(m, p, 1), loss, g_c, g_b


_COMPILED: dict[str, object] = {}


def _cluster_group_compiled():
    """``_cluster_group`` を torch.compile したもの（形を固定．組ごとの形は同じなので，コンパイルは最初の 1 回だけ）．"""
    if "fn" not in _COMPILED:
        _COMPILED["fn"] = torch.compile(_cluster_group, dynamic=False)
    return _COMPILED["fn"]


def position_groups(n_pos: int, n_groups: int, generator: torch.Generator | None = None) -> Tensor:
    """位置の組分け (n_groups, n_pos / n_groups)（CPU の long）．位置を乱数で並べ替えて同じ数ずつに分ける．

    データ並列と勾配の蓄積では，1 回の更新の全画像・全 GPU で同じ組分けを使う（画像ごとに組分けを変えると，標準の方法と
    同じになって位置を縛れない）．そのため generator は更新の番号だけから種を作り，GPU の番号を混ぜない．
    組が 1 つか，位置 1 つずつなら，並べ替えは結果に効かないので行わない（乱数を引かない）．
    """
    if n_groups < 1 or n_pos % n_groups:
        raise ValueError(f"位置の数 {n_pos} を {n_groups} 組に等分できない")
    if n_groups in (1, n_pos):
        order = torch.arange(n_pos)
    else:
        order = torch.randperm(n_pos, generator=generator)
    return order.view(n_groups, n_pos // n_groups)


def cluster_prediction_loss(logits: Tensor, assignments: Tensor, temp: float = 0.12, compiled: bool = False) -> Tensor:
    """CAPI の予測の損失．予測器の logit (B, ..., K) の softmax(· / temp) と割り当て (B, ..., K) の交差エントロピーを，
    画像ごとに平均した (B,)（float32）．compiled なら交差エントロピーを torch.compile で融合して計算する．
    """
    b, k = logits.shape[0], logits.shape[-1]
    ce = soft_cross_entropy(logits.reshape(-1, k), assignments.detach().reshape(-1, k), temp, compiled=compiled)
    return ce.view(b, -1).mean(1)


def _position_mi(sums: Tensor) -> Tensor:
    """位置ごとの割り当ての和 (N, K) から，位置を一様としたときの I(位置; 割り当て)（nats）．
    p(c|n) は行ごとに和を 1 にしたもの，p(c) はその位置の平均で，I = 位置の平均 KL(p(c|n) || p(c))．"""
    p = sums.double()
    p = p / p.sum(-1, keepdim=True).clamp_min(1e-300)
    marg = p.mean(0, keepdim=True)
    return (torch.xlogy(p, p) - torch.xlogy(p, marg)).sum(-1).mean()  # 0 log 0 = 0（p(c) = 0 なら p(c|n) も 0）


@torch.no_grad()
def position_information(q: Tensor, generator: torch.Generator | None = None,
                         chunk_bytes: int = 2 ** 28) -> tuple[Tensor, Tensor]:
    """割り当て q (B, N, K)（トークンごとに和が 1）が位置の情報をどれだけ持つか（位置の崩壊の見張り）．

    返すのは (I, I0)（どちらも nats のスカラー，float64）．
    - I: 位置と割り当ての相互情報量．p(c|n) をバッチの平均 q[:, n, :]，p(c) を位置の平均とし，位置を一様として
      I = (1/N) Σ_n KL(p(c|n) || p(c))．
    - I0: 画像ごとに独立に位置の番号を並べ替えた q で求めた同じ量．p(c|n) を有限の枚数から推定するので，位置と無関係な
      割り当てでも I は 0 より大きく出る．I0 はその偏りの大きさの目安で，I − I0 が偏りを除いた位置の情報量になる．

    I0 は位置ごとに均す制約のない割り当ての偏りを表す．位置ごとの Sinkhorn では p(c|n) が作り方からほぼ一様になり，
    I はほぼ 0 で，並べ替えるとその均しが崩れるので I − I0 は負（≈ −I0）になる．このときは I − I0 でなく I を見る．
    位置の組ごとに均す Sinkhorn でも，組の中の均しで偏りが減るので，位置と無関係な割り当てで I − I0 は少し負に出る．

    q を写した大きいテンソルは作らない: 並べ替えは画像を chunk_bytes に収まる枚数ずつに分けて，位置ごとの和 (N, K) に
    足し込む．並べ替えの乱数は generator から引く（学習の乱数の流れに触れないよう，専用のものを渡す）．
    データ並列では，位置ごとの和を全 GPU で足してから求める（位置ごとの Sinkhorn と同じく，全 GPU のバッチの統計）．
    このときはすべての GPU が呼ぶこと．
    """
    b, n, k = q.shape
    sums = q.sum(0, dtype=torch.float32)
    shuf = torch.zeros_like(sums)
    step = max(1, chunk_bytes // (n * k * q.element_size()))
    for i in range(0, b, step):
        qc = q[i:i + step]
        perm = torch.rand(qc.shape[0], n, generator=generator, device=q.device).argsort(1)
        shuf += torch.gather(qc, 1, perm[..., None].expand(-1, -1, k)).sum(0, dtype=torch.float32)
    both = _all_sum(torch.stack([sums, shuf]))
    return _position_mi(both[0]), _position_mi(both[1])
