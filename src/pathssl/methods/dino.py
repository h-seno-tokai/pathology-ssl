"""自己蒸留（DINO と iBOT）．

1 回の更新（勾配の蓄積はしない）:

1. 読み出しのワーカーが作ったバッチ（uint8 のタイルと iBOT の隠し方）を GPU に送り，クロップと拡張を GPU で行う．
2. teacher（勾配なし）に大きいクロップ 2 枚を通す．student に大きいクロップ 2 枚（パッチの一部を隠す）と小さいクロップ 8 枚を通す．
   Recurrent Depth のモデルは，画像ごとに反復回数を引き，10 枚のクロップと teacher で同じ回数を使う．
3. 損失 = DINO ＋ iBOT ＋ KDE × 重み ＋ MoE の負荷の補助の損失 × 係数．損失は float32 で計算する．
4. 逆伝播，勾配のクリップ（全パラメータのノルム），最初の数 % のステップはヘッドの最後の層を更新しない（``after_clip``），AdamW．
5. teacher を student の EMA で更新し（エンジン），centering の中心を更新する（``after_ema``）．
"""

from __future__ import annotations

import copy

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch import Tensor, nn

from pathssl.backbone import ViT, build_vit, sample_iterations
from pathssl.masking import mask_args
from pathssl.methods.base import Built, Method
from pathssl.methods.common import _seed, count, gpu_mem_gib
from pathssl.methods.registry import register_method
from pathssl.ssl import Centering, DINOHead, dino_loss_per_image, ibot_loss_per_image, kde_loss
from pathssl.ssl.jepa import sinkhorn_knopp
from pathssl.train.augment import multi_crop


class SSLNet(nn.Module):
    """backbone と，DINO・iBOT のヘッド．データ並列で 1 回の forward にまとめるため，学習の順伝播をここに置く．"""

    def __init__(self, backbone: ViT, out_dim: int, hidden: int, bottleneck: int):
        super().__init__()
        self.backbone = backbone
        d = backbone.spec.width
        self.dino = DINOHead(d, out_dim, hidden, bottleneck)
        self.ibot = DINOHead(d, out_dim, hidden, bottleneck)

    def forward(self, glob: Tensor, local: Tensor | None = None, mask: Tensor | None = None,
                select: Tensor | None = None, iters_g=None, iters_l=None) -> dict[str, Tensor]:
        og = self.backbone(glob, mask=mask, iters=iters_g)
        cls = og["cls_token"]  # 評価の読み出し（readout）によらず本物の CLS
        cls_all = cls
        if local is not None:
            ol = self.backbone(local, iters=iters_l)
            cls_all = torch.cat([cls, ol["cls_token"]])
        out = {"dino": self.dino(cls_all), "cls": cls}
        if select is not None:
            out["ibot"] = self.ibot(og["patch"][select])
        return out


@register_method("dino")
class DinoMethod(Method):
    supports_accum = False
    supports_uneven = True
    ddp_find_unused = False
    mask_needs = ("masks",)

    def check_spec(self, spec) -> None:
        if not (spec.cls_token and spec.mask_token):
            raise ValueError("CLS か隠し用のトークンを持たない（CAPI の形の）backbone は ssl.method が ca のときだけ使う")

    def build(self) -> Built:
        e = self.engine
        s, o = e.cfg["ssl"], e.cfg["optim"]
        student = SSLNet(build_vit(e.spec), s["out_dim"], s["head_hidden"], s["head_bottleneck"]).to(e.device)
        student.backbone.set_checkpointing(o.get("grad_checkpointing") or 0)
        teacher = copy.deepcopy(student)
        teacher.backbone.set_checkpointing(0)
        teacher.requires_grad_(False)
        self.last_layers = [student.dino.last_layer.weight_v, student.ibot.last_layer.weight_v]
        # EMA は student と teacher の全パラメータに同じ順でかける
        return Built(student=student, teacher=teacher, compile=[student.backbone, teacher.backbone],
                     named=list(student.named_parameters()), s_params=list(student.parameters()),
                     t_params=list(teacher.parameters()))

    def after_build(self) -> None:
        e = self.engine
        s = e.cfg["ssl"]
        self.dino_center = Centering(s["out_dim"], s["center_momentum"]).to(e.device)
        self.ibot_center = Centering(s["out_dim"], s["center_momentum"]).to(e.device)

    def mask_kind(self) -> tuple[str, dict]:
        """隠し方の名前と生成器の引数: 設定の ``mask``．``kind`` が無ければ既定の大きいクロップ 2 枚の iBOT の隠し方（引数は
        生成器の既定値）．"""
        m = self.engine.cfg.get("mask") or {}
        name = m.get("kind") or "ibot"
        return name, mask_args(name, m)

    # ------------------------------------------------------------------ 1 回の更新

    def _forward_teacher(self, glob: Tensor, gmask: Tensor, iters_g, log_routes: bool, log_rd: bool):
        e = self.engine
        bb = e.teacher.backbone
        recurrent = e.spec.recurrent is not None
        e.moe_aux.teacher_recording(log_routes)
        if recurrent:
            bb.start_diagnostics(log_rd)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            t = e.teacher(glob, select=gmask, iters_g=iters_g)
        routes = e.moe_aux.teacher_routes() if log_routes else []
        rd = bb.take_diagnostics() if recurrent else None
        e.moe_aux.teacher_recording(False)
        return t, routes, rd

    def steps(self, batches: list[dict], step: int, log_now: bool, caps: list[list]) -> list[dict]:
        (batch,) = batches
        e = self.engine
        dev = e.device
        s_cfg = e.cfg["ssl"]
        sc = e.sched.at(step)
        moe = e.moe_aux

        img = batch["img"].to(dev, non_blocking=True)
        b = img.shape[0]
        gen = torch.Generator(device=dev)
        gen.manual_seed(_seed(e.seed, e.rank, step, 3))
        with torch.no_grad():
            glob, loc = multi_crop(img, e.aug, gen)
        gmask = batch["masks"].to(dev, non_blocking=True).transpose(0, 1).reshape(2 * b, -1)
        iters = iters_g = iters_l = None
        rec_spec = e.spec.recurrent
        if rec_spec is not None:
            cpu_gen = torch.Generator().manual_seed(_seed(e.seed, e.rank, step, 4))
            iters = sample_iterations(b, rec_spec, generator=cpu_gen).to(dev)
            iters_g, iters_l = iters.repeat(2), iters.repeat(8)
            for k, net in ((5, e.student), (6, e.teacher)):
                sg = torch.Generator(device=dev)
                sg.manual_seed(_seed(e.seed, e.rank, step, k))
                net.backbone.set_state_generator(sg)

        t, routes, rd = self._forward_teacher(glob, gmask, iters_g, log_routes=moe.active, log_rd=log_now)

        moe.start()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            o = e.model(glob, loc, mask=gmask, select=gmask, iters_g=iters_g, iters_l=iters_l)

        temp, tau_s = sc["temp"], float(s_cfg["student_temp"])
        tp = self._teacher_probs(self.dino_center, t["dino"], temp).view(2, b, -1)
        n_views = o["dino"].shape[0] // b
        dino_img = dino_loss_per_image(o["dino"].view(n_views, b, -1), tp, tau_s)
        img_index = gmask.nonzero()[:, 0]
        ibot_crop = ibot_loss_per_image(o["ibot"], self._teacher_probs(self.ibot_center, t["ibot"], temp), img_index, 2 * b,
                                        tau_s)
        ibot_img = ibot_crop.view(2, b).mean(0)
        kde = kde_loss(o["cls"][:b], float(s_cfg["kde_kappa"]), sizes=getattr(e, "local_sizes", None))
        loss = dino_img.mean() + float(s_cfg["ibot_weight"]) * ibot_img.mean() + float(s_cfg["kde_weight"]) * kde
        aux, bal_layers = moe.loss()
        if aux is not None:
            loss = loss + aux
        if not torch.isfinite(loss):
            raise FloatingPointError(f"損失が有限でない（ステップ {step}）")
        scale = getattr(e, "loss_scale", 1.0)  # GPU ごとの枚数が不揃いのときだけ 1 でない（エンジンの local_batch）
        (loss if scale == 1.0 else loss * scale).backward()
        # 振り分けの記録は backward の後に写す（活性化の再計算が backward の中で足す記録も含めて，偏りの更新と記録に使う）
        moe.capture(caps)
        self._t = t
        return [{"batch": batch, "loss": loss, "dino_img": dino_img, "ibot_img": ibot_img, "kde": kde,
                 "bal_layers": bal_layers, "t": t, "tp": tp, "o": o, "routes": routes, "rd": rd, "iters": iters}]

    def after_clip(self, clip: float | None, step: int, log_now: bool) -> None:
        e = self.engine
        if step < e.sched.freeze_last:
            for p in self.last_layers:
                p.grad = None
        self._before = torch._foreach_mul(e.s_params, 1.0) if (e.main and log_now) else None

    @torch.no_grad()
    def _teacher_probs(self, center: Centering, logits: Tensor, temp: float) -> Tensor:
        """teacher の出力の確率 (行, K)．``ssl.teacher_norm`` が centering なら中心を引いた softmax，sinkhorn なら DINOv2 と同じ
        く logit を温度で割って Sinkhorn-Knopp（データ並列では全 GPU の行で均す．float32）をかける（行ごとに和が 1）．
        iBOT は隠したパッチの行だけで均す．行が無ければ空の配列を返す．"""
        s_cfg = self.engine.cfg["ssl"]
        if s_cfg.get("teacher_norm", "centering") != "sinkhorn":
            return center.probs(logits, temp)
        distributed = dist.is_available() and dist.is_initialized()
        return sinkhorn_knopp(logits.float() / temp, int(s_cfg["sinkhorn_iters"]), distributed=distributed)

    def after_ema(self) -> None:
        t = self._t
        if self.engine.cfg["ssl"].get("teacher_norm", "centering") != "sinkhorn":  # sinkhorn では中心を使わない
            self.dino_center.update(t["dino"])
            self.ibot_center.update(t["ibot"])
        self._t = None

    # ------------------------------------------------------------------ 記録

    def record(self, micro, sc, total_norm, gnorms, moe_stats, log_now) -> None:
        e = self.engine
        before, self._before = self._before, None
        if before is not None:
            with torch.no_grad():
                delta = torch._foreach_sub(e.s_params, before)
                pos = {id(p): i for i, p in enumerate(e.s_params)}
                for k2, ps in e.groups.items():
                    d = torch.linalg.vector_norm(torch.stack(torch._foreach_norm([delta[pos[id(p)]] for p in ps])))
                    w = torch.linalg.vector_norm(torch.stack(torch._foreach_norm(ps)))
                    e.rec.add(f"weight/update_ratio/{k2}", d / w.clamp_min(1e-12))
            del before, delta
        (x,) = micro
        self._record(e.step, x["batch"], sc, x["loss"], x["dino_img"], x["ibot_img"], x["kde"], x["bal_layers"],
                     total_norm, gnorms, x["t"], x["tp"], x["o"], x["routes"], x["rd"], moe_stats, x["iters"], log_now)

    def _record(self, step, batch, sc, loss, dino_img, ibot_img, kde, bal_layers, total_norm, gnorms, t, tp, o,
                routes, rd, moe_stats, iters, log_now) -> None:
        e = self.engine
        r = e.rec
        b = dino_img.shape[0]
        r.add("loss/total", loss)
        r.add("loss/dino", dino_img.mean())
        r.add("loss/ibot", ibot_img.mean())
        r.add("loss/kde", kde)
        if bal_layers:
            r.add("loss/moe_aux", torch.stack(bal_layers).sum())
            for (i, _), v in zip(e.moe_aux.blocks, bal_layers):
                r.add(f"loss/moe_aux/b{i:02d}", v)
        for k, v in sc.items():
            r.add(f"sched/{k}", v)
        r.add("grad/total_norm", total_norm)
        r.add("grad/clipped", (total_norm > float(e.cfg["optim"]["clip_grad"])).float())
        for k, v in gnorms.items():
            r.add(f"grad/norm/{k}", v)

        g = e.groups_of(batch)
        for kind in ("mag", "project"):
            n = e.n_groups[kind]
            r.add_table(f"loss_dino_by_{kind}", torch.zeros(n, device=e.device).index_add_(0, g[kind], dino_img.detach()))
            r.add_table(f"loss_ibot_by_{kind}", torch.zeros(n, device=e.device).index_add_(0, g[kind], ibot_img.detach()))
            r.add_table(f"n_by_{kind}", count(g[kind], n))
        if iters is not None:
            r.add_table("iters_hist", count(iters, e.spec.recurrent.max_iters + 1))
        if routes:
            e.record_routes(routes, g, b)

        if log_now:
            with torch.no_grad():
                h = -(tp * tp.clamp_min(1e-20).log()).sum(-1).mean()
                r.add("collapse/teacher_entropy", h)
                r.add("collapse/kl", dino_img.mean() - h)
                r.add("collapse/center_norm", self.dino_center.center.norm())
                r.add("collapse/ibot_center_norm", self.ibot_center.center.norm())
                k = t["dino"].shape[-1]
                r.add("collapse/prototypes_used", (count(t["dino"].argmax(-1), k) > 0).sum().float())
                z = F.normalize(o["cls"][:b].float(), dim=-1)
                r.add("collapse/cls_std", z.std(0).mean())
                pn = {k: torch.linalg.vector_norm(torch.stack(torch._foreach_norm(ps))) for k, ps in e.groups.items()}
                for k2, v in pn.items():
                    r.add(f"weight/norm/{k2}", v)
                e.record_moe(moe_stats)
                if rd:
                    for st in rd:
                        if "change" in st:
                            r.add(f"rd/change/i{st['iter']:02d}", st["change"] / st["n"])
                        else:
                            r.add("rd/patch_cos", st["patch_cos"] / st["n"])
                    r.add("rd/iters_mean", iters.float().mean())
            r.add("speed/gpu_mem_gib", gpu_mem_gib(e.device))

    # ------------------------------------------------------------------ 保存

    def teacher_state(self) -> dict:
        return {"teacher": self.engine.teacher.state_dict(), "dino_center": self.dino_center.center.cpu(),
                "ibot_center": self.ibot_center.center.cpu()}

    def load_teacher(self, d: dict) -> None:
        e = self.engine
        e.teacher.load_state_dict(d["teacher"])
        self.dino_center.center.copy_(d["dino_center"].to(e.device))
        self.ibot_center.center.copy_(d["ibot_center"].to(e.device))
