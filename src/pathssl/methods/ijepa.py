"""I-JEPA（V-JEPA 2.1 の深い層の監督を含む）: multi-block で隠し，student は context のパッチだけを処理し，predictor が目標の
位置の target encoder（student の EMA）の ``ijepa.layers`` のブロックの出力を予測する（二乗誤差）．student の CLS から目標の側の
画像全体のパッチの平均を予測する項と，VICReg の項（``pathssl.methods.regularizers.vicreg``）を足す．流れの詳しい説明は
``pathssl.methods.jepa_base`` の docstring．
"""

from __future__ import annotations

import copy

import torch
from torch import Tensor

from pathssl.backbone import build_vit
from pathssl.methods.base import Built
from pathssl.methods.common import _seed
from pathssl.methods.jepa_base import JepaFamily, photo_spec
from pathssl.methods.jepa_parts import JEPANet, TargetNet, _ln, layer_decay_fn
from pathssl.methods.registry import register_method
from pathssl.methods.regularizers import reg_section
from pathssl.methods.regularizers.gram import GramAnchor
from pathssl.methods.regularizers.sac import SACReg
from pathssl.methods.regularizers.vicreg import VICReg
from pathssl.ssl import gather_tokens, latent_regression_loss
from pathssl.train.augment import single_view


@register_method("ijepa")
class IJepaMethod(JepaFamily):
    ssl_method = "ijepa"

    def check_spec(self, spec) -> None:
        if not (spec.cls_token and spec.mask_token):
            raise ValueError("CLS か隠し用のトークンを持たない（CAPI の形の）backbone は ssl.method が ca のときだけ使う")

    def build(self) -> Built:
        e = self.engine
        o, j = e.cfg["optim"], self.section
        method = self.ssl_method
        self.vicreg = VICReg.from_config(reg_section(e.cfg, "vicreg"), method, None)
        self.photo = photo_spec(j, method)
        self.sac = SACReg.from_config(reg_section(e.cfg, "sac"), method, e.spec, e.local_batch * e.world)
        self.gram = GramAnchor.from_config(e.cfg, method)
        self.vicreg.check_batch(method, e.local_batch * (e.world if self.vicreg.gather else 1))
        student = JEPANet(build_vit(e.spec), method, j).to(e.device)
        student.backbone.set_checkpointing(o.get("grad_checkpointing") or 0)
        teacher = TargetNet(copy.deepcopy(student.backbone))
        teacher.backbone.set_checkpointing(0)
        teacher.requires_grad_(False)
        heads = [student.predictor]
        named = list(student.named_parameters())
        decay = o.get("layer_decay")
        layer_scale = None if decay is None else layer_decay_fn(float(decay), e.spec.depth)
        scales = {}
        if float(j["patch_embed_lr_scale"]) != 1.0:
            scales["backbone.patch_embed."] = float(j["patch_embed_lr_scale"])
        # EMA は backbone にかける
        return Built(student=student, teacher=teacher, compile=[student.backbone, teacher.backbone] + heads,
                     named=named, s_params=list(student.backbone.parameters()),
                     t_params=list(teacher.backbone.parameters()), lr_scales=scales, layer_scale=layer_scale)

    ctx_weights = property(lambda self: self.vicreg.ctx_weights)

    # ------------------------------------------------------------------ 1 回の更新

    def steps(self, batches: list[dict], step: int, log_now: bool, caps: list[list]) -> list[dict]:
        """回ごとに forward と backward を行い，損失を回数で割って勾配を足し合わせる（データ並列では最後の回でだけ同期する）．"""
        e = self.engine
        n = len(batches)
        micro = []
        for i, batch in enumerate(batches):
            with e.no_sync(i, n):
                r = self._micro_step(batch, step * n + i, log_now and i == n - 1)
                # 振り分けの記録は backward の前に写す（活性化の再計算が backward の中で足す記録は，負荷を数えるトークンを
                # 選ばない）
                e.moe_aux.capture(caps)
                (r["loss"] / n).backward()
            micro.append(r)
        return micro

    def _micro_step(self, batch: dict, seed_step: int, keep_outputs: bool) -> dict:
        """1 回の forward と損失．seed_step は乱数の種に使う番号（蓄積しなければ更新の番号と同じ）．
        keep_outputs なら，記録に使う target encoder と student の出力を返す（そのほかの回は捨ててメモリを空ける）．"""
        e = self.engine
        dev = e.device
        j = self.section
        moe = e.moe_aux
        img = batch["img"].to(dev, non_blocking=True)
        gen = torch.Generator(device=dev)
        gen.manual_seed(_seed(e.seed, e.rank, seed_step, 3))
        with torch.no_grad():
            t_img, view = single_view(img, e.aug, gen, color=bool(j["color_context"]), **self._photo_kw())
        keep = batch["ctx"].to(dev, non_blocking=True)
        tgt = batch["tgt"].to(dev, non_blocking=True)

        # 目標（勾配なし）．MoE の振り分けは，評価と同じ隠さない画像を通す target encoder で記録する
        tb = e.teacher.backbone
        route_teacher = moe.active
        moe.teacher_recording(route_teacher)
        t_out: dict[str, Tensor] = {}
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            to = tb(t_img, layers=list(j["layers"]))
            t_out["full"] = torch.cat([h[:, e.student.skip:] for h in to["layers"]], dim=-1)
            t_out["patch"] = to["patch"]
        routes = moe.teacher_routes() if route_teacher else []
        moe.teacher_recording(False)

        moe.start()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            o = e.model(view, keep, tgt)

        parts: dict[str, Tensor] = {}
        nl = len(j["layers"])
        target = gather_tokens(t_out["full"], tgt)
        main_img = latent_regression_loss(o["pred"], target, kind=str(j["loss"]), n_layers=nl, per_image=True)
        cls_t = _ln(t_out["patch"].float().mean(1))
        cls_img = (o["cls_pred"].float() - cls_t).square().mean(-1)
        loss = main_img.mean() + float(j["cls_weight"]) * cls_img.mean()
        parts["cls"] = cls_img.mean()
        loss = self.vicreg.add(loss, parts, o["cls_pred"], o.get("ctx"), t_out["patch"], keep_outputs)
        if keep_outputs:
            with torch.no_grad():
                # context の位置の目標の平均を，すべての目標の予測とみなしたときの損失（写しの基準）
                base = gather_tokens(t_out["full"], keep).mean(1)[:, None, None].expand_as(target)
                ref = latent_regression_loss(base, target, kind=str(j["loss"]), n_layers=nl)
                parts["copy_ratio"] = main_img.mean().detach() / ref.clamp_min(1e-12)
        aux, bal_layers = moe.loss()
        if aux is not None:
            loss = loss + aux
        if not torch.isfinite(loss):
            raise FloatingPointError(f"損失が有限でない（ステップ {e.step}）")
        out = {"loss": loss, "main_img": main_img.detach(), "parts": {k: v.detach() for k, v in parts.items()},
               "bal_layers": [v.detach() for v in bal_layers], "routes": routes, "batch": batch}
        if keep_outputs:
            out["t_out"] = t_out
            if "cls" in o:
                out["cls"] = o["cls"].detach()
        return out

