"""自己蒸留の損失．DINO（CLS），iBOT（隠したパッチ），KDE の正則化．

teacher の出力は，出力のバッチの平均の EMA（中心）を引いてから温度で割って softmax をとる（centering と sharpening）．
中心は DINO と iBOT で別に持ち，係数 0.9 で更新する．データ並列では，バッチの平均を全 GPU で平均してから更新する．
iBOT の中心は，teacher のヘッドを通した隠した位置のパッチの出力の平均で更新する（全パッチをヘッドに通すとメモリが足りないため）．

損失は画像ごとの値（形は (B,)）で返し，倍率やがん種ごとの内訳の記録にも使う．
交差エントロピーは，log softmax や積の大きな一時配列（行数 × プロトタイプの数の float32）を残さないよう，
CE = logsumexp(s/τ) − Σ_k p_k s_k/τ（Σ p = 1）で行のかたまりごとに計算し，逆伝播でも softmax を計算し直す．
"""

from __future__ import annotations

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch import Tensor, nn


def _all_mean(x: Tensor) -> Tensor:
    if dist.is_available() and dist.is_initialized():
        x = x.clone()
        dist.all_reduce(x)
        x /= dist.get_world_size()
    return x


class Centering(nn.Module):
    def __init__(self, dim: int, momentum: float = 0.9):
        super().__init__()
        self.momentum = momentum
        self.register_buffer("center", torch.zeros(1, dim))

    @torch.no_grad()
    def probs(self, logits: Tensor, temp: float) -> Tensor:
        return F.softmax((logits.float() - self.center) / temp, dim=-1)

    @torch.no_grad()
    def update(self, logits: Tensor) -> None:
        if logits.shape[0] == 0:
            return
        mean = _all_mean(logits.float().mean(0, keepdim=True))
        self.center.mul_(self.momentum).add_(mean, alpha=1 - self.momentum)


class _SoftCE(torch.autograd.Function):
    """行ごとの交差エントロピー −Σ_k t_k log softmax(scale · x)_k（t は確率，勾配なし）．"""

    @staticmethod
    def forward(ctx, x: Tensor, target: Tensor, scale: float, chunk: int) -> Tensor:
        out = torch.empty(x.shape[0], dtype=torch.float32, device=x.device)
        for a in range(0, x.shape[0], chunk):
            lx = x[a:a + chunk].float() * scale
            out[a:a + chunk] = torch.logsumexp(lx, -1) - (target[a:a + chunk].float() * lx).sum(-1)
        ctx.save_for_backward(x, target)
        ctx.scale, ctx.chunk = scale, chunk
        return out

    @staticmethod
    def backward(ctx, grad_out: Tensor):
        x, target = ctx.saved_tensors
        grad = torch.empty_like(x)
        for a in range(0, x.shape[0], ctx.chunk):
            p = torch.softmax(x[a:a + ctx.chunk].float() * ctx.scale, -1)
            g = (p - target[a:a + ctx.chunk].float()) * (ctx.scale * grad_out[a:a + ctx.chunk].view(-1, 1))
            grad[a:a + ctx.chunk] = g.to(grad.dtype)
        return grad, None, None, None


def _soft_ce_fwd(x: Tensor, target: Tensor, scale: float) -> tuple[Tensor, Tensor]:
    lx = x.float() * scale
    mx = lx.amax(-1, keepdim=True)
    lse = mx + (lx - mx).exp().sum(-1, keepdim=True).log()
    return (lse - (target.float() * lx).sum(-1, keepdim=True)).squeeze(-1), lse


def _soft_ce_bwd(x: Tensor, target: Tensor, lse: Tensor, grad_out: Tensor, scale: float) -> Tensor:
    lx = x.float() * scale
    return (((lx - lse).exp() - target.float()) * (scale * grad_out[:, None])).to(x.dtype)


_COMPILED: dict[str, object] = {}


def _compiled(name: str, fn):
    if name not in _COMPILED:
        _COMPILED[name] = torch.compile(fn, dynamic=False)
    return _COMPILED[name]


class _SoftCECompiled(torch.autograd.Function):
    """``_SoftCE`` と同じ値と勾配を，行を分けずに torch.compile で融合して計算する（float32 の一時配列を作らない）．
    logsumexp は forward で求めたものを backward で使う．"""

    @staticmethod
    def forward(ctx, x: Tensor, target: Tensor, scale: float) -> Tensor:
        out, lse = _compiled("fwd", _soft_ce_fwd)(x, target, scale)
        ctx.save_for_backward(x, target, lse)
        ctx.scale = scale
        return out

    @staticmethod
    def backward(ctx, grad_out: Tensor):
        x, target, lse = ctx.saved_tensors
        return _compiled("bwd", _soft_ce_bwd)(x, target, lse, grad_out.contiguous(), ctx.scale), None, None


def soft_cross_entropy(x: Tensor, target: Tensor, temp: float, chunk: int = 2048, compiled: bool = False) -> Tensor:
    """行ごとの交差エントロピー −Σ_k t_k log softmax(x / temp)_k（float32．t は確率で勾配なし）．
    compiled なら torch.compile で融合した計算（同じ式．形ごとに 1 回コンパイルする）．"""
    if compiled:
        return _SoftCECompiled.apply(x, target, 1.0 / temp)
    return _SoftCE.apply(x, target, 1.0 / temp, chunk)


class _DinoCE(torch.autograd.Function):
    """student (V_s, B, K) と teacher の確率 (V_t, B, K) の，同じクロップどうしを除く組の交差エントロピーの和 (B,)．"""

    @staticmethod
    def forward(ctx, s: Tensor, t: Tensor, scale: float) -> Tensor:
        v_s, v_t = s.shape[0], t.shape[0]
        out = torch.zeros(s.shape[1], dtype=torch.float32, device=s.device)
        for i in range(v_s):
            lx = s[i].float() * scale
            lse = torch.logsumexp(lx, -1)
            for j in range(v_t):
                if i != j:
                    out += lse - (t[j] * lx).sum(-1)
        ctx.save_for_backward(s, t)
        ctx.scale = scale
        return out

    @staticmethod
    def backward(ctx, grad_out: Tensor):
        s, t = ctx.saved_tensors
        v_s, v_t = s.shape[0], t.shape[0]
        grad = torch.empty_like(s)
        tsum = t.sum(0)
        for i in range(v_s):
            p = torch.softmax(s[i].float() * ctx.scale, -1)
            n = v_t - (1 if i < v_t else 0)
            tt = tsum - t[i] if i < v_t else tsum
            grad[i] = ((n * p - tt) * (ctx.scale * grad_out.view(-1, 1))).to(grad.dtype)
        return grad, None, None


def dino_loss_per_image(student_logits: Tensor, teacher_probs: Tensor, student_temp: float = 0.1) -> Tensor:
    """student (V_s, B, K) と teacher (V_t, B, K) の，同じクロップどうしを除く組の交差エントロピーの平均 (B,)．

    クロップの番号は teacher の V_t 枚が student の先頭の V_t 枚と同じ画像（大きいクロップ）である．
    """
    v_s, v_t = student_logits.shape[0], teacher_probs.shape[0]
    n_pairs = v_s * v_t - min(v_s, v_t)
    return _DinoCE.apply(student_logits, teacher_probs.float(), 1.0 / student_temp) / n_pairs


def ibot_loss_per_image(student_logits: Tensor, teacher_probs: Tensor, image_index: Tensor, n_images: int,
                        student_temp: float = 0.1) -> Tensor:
    """隠したパッチ (M, K) の交差エントロピーを画像（クロップ）ごとに平均した (n_images,)．隠していない画像は 0．"""
    ce = soft_cross_entropy(student_logits, teacher_probs, student_temp)
    sums = ce.new_zeros(n_images).index_add_(0, image_index, ce)
    counts = torch.bincount(image_index, minlength=n_images).clamp_min(1)
    return sums / counts


def kde_loss(z: Tensor, kappa: float = 5.0, sizes: list[int] | None = None) -> Tensor:
    """KDE の正則化 (1/n) sum_i log sum_j exp(kappa z_i^T z_j)（Virchow2）．z は長さ 1 に正規化する前の特徴 (B, D)．

    データ並列では，j を全 GPU のバッチにわたってとる（勾配も各 GPU に戻る）．GPU ごとの枚数が不揃いなら sizes に全 GPU の
    枚数を順に与える（多い枚数まで 0 で埋めて集め，埋めた行を除く）．
    """
    z = F.normalize(z.float(), dim=-1)
    zall = z
    if dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1:
        from torch.distributed._functional_collectives import all_gather_tensor_autograd

        uneven = sizes is not None and len(set(sizes)) > 1
        if uneven:
            if len(sizes) != dist.get_world_size() or sizes[dist.get_rank()] != z.shape[0]:
                raise ValueError(f"sizes {sizes} が GPU の数と枚数（{z.shape[0]}）に合わない")
            n = max(sizes)
            zp = F.pad(z, (0, 0, 0, n - z.shape[0]))
            zall = all_gather_tensor_autograd(zp, gather_dim=0, group=dist.group.WORLD)
            keep = torch.cat([torch.arange(s, device=z.device) + r * n for r, s in enumerate(sizes)])
            zall = zall.index_select(0, keep)
        else:
            zall = all_gather_tensor_autograd(z, gather_dim=0, group=dist.group.WORLD)
    return torch.logsumexp(kappa * (z @ zall.T), dim=1).mean()
