"""MoE の負荷の補助の損失と，補助の損失を使わない均し方の偏りの更新（DeepSeekMoE と Wang ら）．

学習のエンジンと手法は MoE の層の内部（``records``，``keep_topi``，``update_bias``）を直に触らず，この口を通す．
"""

from __future__ import annotations

import torch
import torch.distributed as dist
from torch import Tensor

from pathssl.methods.common import count
from pathssl.nn.ffn.moe import MoEFFN, load_balance_loss


def moe_counts(m: MoEFFN) -> Tensor | None:
    """勾配を計算した順伝播で，負荷を数えるトークンが各エキスパートを選んだ回数の和．"""
    recs = [r for r in (m.records or []) if r.grad]
    if not recs:
        return None
    return torch.stack([r.counts for r in recs]).sum(0)


@torch.no_grad()
def update_moe_bias(student_layers: list[MoEFFN], teacher_layers: list[MoEFFN]) -> None:
    """補助の損失を使わない均し方: student の偏りの値を，このステップの負荷で更新し，teacher に写す．"""
    for m, mt in zip(student_layers, teacher_layers):
        if m.spec.balance != "bias":
            continue
        c = moe_counts(m)
        if c is None:
            continue
        if dist.is_available() and dist.is_initialized():
            c = c.clone()
            dist.all_reduce(c)
        m.update_bias(c)
        mt.bias.copy_(m.bias)


def moe_aux_loss(layers: list[MoEFFN], n_experts: int, top_k: int, weight) -> tuple[Tensor | None, list[Tensor]]:
    """MoE の負荷の補助の損失（係数を掛けた和）と層ごとの値．偏りの値で均す層は損失に足さない．weight は係数を返す関数．"""
    bal_layers, used = [], []
    if not layers:
        return None, bal_layers
    for m in layers:
        v = load_balance_loss(m.records, n_experts, top_k)
        if v is not None:
            bal_layers.append(v)
            if m.spec.balance != "bias":
                used.append(v)
    if not used:
        return None, bal_layers
    return weight() * torch.stack(used).sum(), bal_layers


def record_moe(rec, layers: list[tuple[int, MoEFFN]], moe_stats) -> None:
    """MoE の層ごとの負荷（負荷を数えるトークンで，一様を 1 とした最小・最大），ばらつき，死んだエキスパートの数，
    router のエントロピー，選んだ k 個の得点の和，偏りの値と cosine router の温度．"""
    r = rec
    for (i, m), (recs,) in zip(layers, moe_stats):
        recs = [x for x in recs if x.grad] or recs
        if not recs:
            continue
        c = torch.stack([x.counts for x in recs]).sum(0)
        load = c / c.sum().clamp_min(1)
        tok = sum(x.tokens for x in recs)
        ent = torch.stack([x.entropy for x in recs]).sum() / tok
        e = load.numel()
        r.add(f"moe/load_min/b{i:02d}", load.min() * e)
        r.add(f"moe/load_max/b{i:02d}", load.max() * e)
        r.add(f"moe/load_cv/b{i:02d}", load.std() / load.mean())
        r.add(f"moe/dead/b{i:02d}", (load * e < 0.1).sum().float())
        r.add(f"moe/router_entropy/b{i:02d}", ent)
        tops = [(x.topsum, x.tokens) for x in recs if getattr(x, "topsum", None) is not None]
        if tops:
            r.add(f"moe/topk_sum/b{i:02d}", sum(t * n for t, n in tops) / sum(n for _, n in tops))
        temps = [x.temp for x in recs if getattr(x, "temp", None) is not None]
        if temps:
            r.add(f"moe/router_temp/b{i:02d}", temps[0])
        if m.spec.balance == "bias":
            r.add(f"moe/bias_absmax/b{i:02d}", m.bias.abs().max())


def record_routes(rec, routes, g: dict[str, Tensor], b: int, n_groups: dict[str, int], skip: int, n_experts: int,
                  device) -> None:
    """teacher が処理した画像の，パッチのトークンが選んだエキスパートを，グループごとに数える．"""
    e = n_experts
    for block, recs in routes:
        per_img = torch.zeros(2 * b, e, dtype=torch.long, device=device)
        for x in recs:
            topi = x.topi[:, skip:]
            n = topi.shape[0]
            img = torch.arange(n, device=device).view(-1, 1, 1).expand_as(topi)
            c = count(img * e + topi, n * e).view(n, e)
            rows = x.rows if x.rows is not None else torch.arange(n, device=device)
            per_img.index_add_(0, rows, c)
        per_img = per_img.view(-1, b, e).sum(0)  # teacher が処理したビューの数（DINO は大きいクロップ 2 枚）
        for kind, ids in g.items():
            n = n_groups[kind]
            tab = torch.zeros(n, e, dtype=torch.long, device=device).index_add_(0, ids, per_img)
            rec.add_table(f"route_{kind}/b{block:02d}", tab)


class MoEAux:
    """学習器が持つ MoE の口: student と teacher の MoE の層の記録の始めと終わり，負荷の補助の損失，偏りの更新，記録．"""

    def __init__(self, student_backbone, teacher_backbone, cfg: dict):
        self.cfg = cfg
        self.blocks = student_backbone.moe_layers()  # [(ブロックの番号, 層)]
        self.layers = [m for _, m in self.blocks]
        self.teacher_blocks = teacher_backbone.moe_layers()
        self.teacher_backbone = teacher_backbone
        self.n_experts = student_backbone.spec.moe.n_experts
        self.top_k = student_backbone.spec.moe.top_k
        self.skip = student_backbone.spec.n_prefix

    @property
    def active(self) -> bool:
        return bool(self.layers)

    # ---------------------------------------------------------------- student の振り分けの記録
    def start(self) -> None:
        """student の forward の前: 記録を空にする（選んだ番号は残さない）．"""
        for m in self.layers:
            m.records, m.keep_topi = [], False

    def new_capture(self) -> list[list]:
        return [[] for _ in self.layers]

    def capture(self, caps: list[list]) -> None:
        """backward の前に，今の回の記録を写す（活性化の再計算が backward の中で足す記録を数えない）．"""
        for recs, m in zip(caps, self.layers):
            recs.extend(m.records)

    def restore(self, caps: list[list]) -> None:
        """すべての回の記録を層に戻す（偏りの値の更新と負荷の記録は，すべての回の振り分けを数える）．"""
        for m, recs in zip(self.layers, caps):
            m.records = recs

    def loss(self) -> tuple[Tensor | None, list[Tensor]]:
        return moe_aux_loss(self.layers, self.n_experts, self.top_k, lambda: float(self.cfg["reg"]["moe_aux"]["weight"]))

    def stats(self) -> list:
        return [(m.records,) for m in self.layers]

    def update_bias(self) -> None:
        update_moe_bias(self.layers, [mt for _, mt in self.teacher_blocks])

    def clear(self) -> None:
        for m in self.layers:
            m.records = None
        for _, mt in self.teacher_blocks:
            mt.records = None

    # ---------------------------------------------------------------- teacher の振り分けの記録
    def teacher_recording(self, on: bool) -> None:
        self.teacher_backbone.set_route_recording(on, keep_topi=on)

    def teacher_routes(self) -> list:
        return [(i, m.records) for i, m in self.teacher_blocks]

    # ---------------------------------------------------------------- 記録
    def record(self, rec, moe_stats) -> None:
        record_moe(rec, self.blocks, moe_stats)

    def record_routes(self, rec, routes, g: dict[str, Tensor], b: int, n_groups: dict[str, int], device) -> None:
        record_routes(rec, routes, g, b, n_groups, self.skip, self.n_experts, device)
