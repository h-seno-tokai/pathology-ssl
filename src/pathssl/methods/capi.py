"""CAPI 型（CA．既定の手法）: 逆ブロック＋roll で隠し，target encoder のパッチの出力のクラスタ（位置の組ごとの
Sinkhorn-Knopp）への割り当てを，cross-attention の predictor が隠した位置ごとに予測する（交差エントロピー）．

1 回の更新では，まず target encoder に勾配を蓄積する全回の画像を通して出力を保存し，Sinkhorn-Knopp を 1 回の更新の全画像
（データ並列では全 GPU）でかけて割り当てを作ってから，student の forward と backward を回ごとに行う．位置の組
（``sk_groups``．null なら位置ごと）は更新ごとに乱数で決め直し，全画像・全 GPU で同じにする．predictor も EMA で
target の側に写して ``teacher`` に保存し，評価では画像全体の表現をその最初のブロックで束ねる（readout ``pred``）．
正則化は SACReg（``sac``）と Gram anchoring（``gram``）．流れの詳しい説明は ``pathssl.methods.jepa_base`` の docstring．
"""

from __future__ import annotations

import contextlib
import copy
import dataclasses

import torch
import torch.distributed as dist

from pathssl.backbone import build_vit
from pathssl.masking import select_queries
from pathssl.methods import jepa_parts
from pathssl.methods.base import Built
from pathssl.methods.common import _seed
from pathssl.methods.jepa_base import JepaFamily, photo_spec
from pathssl.methods.jepa_parts import CAPI_QUERY, JEPANet, TargetNet, _rms, check_capi_config, layer_decay_fn, sk_groups
from pathssl.methods.registry import register_method
from pathssl.methods.regularizers import reg_section
from pathssl.methods.regularizers.gram import GramAnchor
from pathssl.methods.regularizers.sac import SACReg
from pathssl.ssl import OnlineClustering, cluster_prediction_loss, gather_rows, gather_tokens, position_groups
from pathssl.train.augment import single_view


@register_method("ca")
class CapiMethod(JepaFamily):
    ssl_method = "capi"
    query_default = CAPI_QUERY  # 予測する位置の選び方と予測する数の式の既定（設定の query.select，query.count が上書きする）

    # ------------------------------------------------------------------ 準備

    def build(self) -> Built:
        """CAPI 型の部品．作る順は乱数の順を決める: student の網，teacher の写し，クラスタリング．"""
        e = self.engine
        o, j = e.cfg["optim"], self.section
        check_capi_config(e.cfg, e.spec)
        vc = reg_section(e.cfg, "vicreg")
        self.ctx_weights = tuple(float(vc.get(k) or 0.0) for k in ("ctx_var_weight", "ctx_cov_weight", "ctx_sim_weight"))
        if any(self.ctx_weights):
            raise ValueError("reg.vicreg.ctx_*_weight（C-JEPA の VICReg）は ijepa だけ（capi）")
        self.photo = photo_spec(j, "capi")
        self.sac = SACReg.from_config(reg_section(e.cfg, "sac"), "capi", e.spec, e.local_batch * e.world)
        self.gram = GramAnchor.from_config(e.cfg, "capi")
        student = JEPANet(build_vit(e.spec), "capi", j, sac_layers=self.sac.layers).to(e.device)
        student.backbone.set_checkpointing(o.get("grad_checkpointing") or 0)
        # backbone と predictor を一緒に写す（RoPE の部品を teacher の中でも共有する）
        t_backbone, t_pred = copy.deepcopy((student.backbone, student.predictor))
        teacher = TargetNet(t_backbone, t_pred)
        teacher.backbone.set_checkpointing(0)
        teacher.requires_grad_(False)
        self.target = None
        self.clustering = self._make_clustering()
        named = list(student.named_parameters())
        decay = o.get("layer_decay")
        layer_scale = None if decay is None else layer_decay_fn(float(decay), e.spec.depth)
        named += [(f"clustering.{n}", p) for n, p in self.clustering.named_parameters()]
        scales = {"clustering.": float(j["centroid_lr_scale"])}
        if float(j["patch_embed_lr_scale"]) != 1.0:
            scales["backbone.patch_embed."] = float(j["patch_embed_lr_scale"])
        wd_scales = {}
        if (o.get("wd_rule") or "default") == "capi":
            # CAPI: クラスタリングは別の AdamW で，weight decay を C と b の両方に（本体の 0.1 倍）かける
            if j.get("centroid_wd_scale") is None:
                raise SystemExit(f"optim.wd_rule が capi なら {self.name}.centroid_wd_scale を与える")
            wd_scales["clustering."] = float(j["centroid_wd_scale"])
        # EMA は backbone と predictor にかける（公開コードと同じ．評価で画像全体の表現を束ねる）
        s_params = list(student.backbone.parameters()) + list(student.predictor.parameters())
        t_params = list(teacher.backbone.parameters()) + list(t_pred.parameters())
        return Built(student=student, teacher=teacher, compile=[student.backbone, teacher.backbone, student.predictor],
                     named=named, s_params=s_params, t_params=t_params, lr_scales=scales, wd_scales=wd_scales,
                     layer_scale=layer_scale, extra_groups={"clustering": list(self.clustering.parameters())})

    def _make_clustering(self):
        e, j = self.engine, self.section
        return OnlineClustering(e.spec.width, int(j["n_clusters"]), float(j["temp_teacher"]),
                                float(j["temp_student"]), int(j["sinkhorn_iters"]),
                                dtype=str(j.get("cluster_dtype") or "float32"),
                                compile=bool(j.get("compile_clustering")),
                                unit_centroids=bool(j.get("fix_centroid_norm"))).to(e.device)

    def after_build(self) -> None:
        e = self.engine
        if self.gram.weight:
            # 錨の backbone は jepa_parts.load_frozen_backbone で読む（呼ぶときに引く）
            self.gram.load_anchor(lambda p, d: jepa_parts.load_frozen_backbone(p, d), e.device, e.spec.width, e.spec.grid)

    # ------------------------------------------------------------------ 1 回の更新

    def steps(self, batches: list[dict], step: int, log_now: bool, caps: list[list]) -> list[dict]:
        """1 回の更新の forward と backward（勾配を蓄積する全回）．回ごとの記録を返す．

        1. target encoder に全回の隠さない画像を通し，パッチの出力を保存する（bfloat16．1,024 枚で約 150 MB）．
        2. 位置の組ごとに，全回の画像（データ並列では全 GPU）のトークンで Sinkhorn-Knopp をかけて割り当てを作り，
           予測する位置の分だけを残す．同じ組の中で重心の損失の勾配を C と b に足し込む．
        3. 回ごとに student の forward と backward を行う（データ並列では最後の回でだけ勾配を同期する）．
        勾配を蓄積しても，同じ画像を 1 回で処理したときと同じ割り当て・損失・勾配になる．
        """
        e = self.engine
        dev = e.device
        j = self.section
        n = len(batches)
        tb = e.teacher.backbone
        moe = e.moe_aux
        route_teacher = moe.active
        views, keeps, queries, feats, routes, anchors = [], [], [], [], [], []
        anchor = self.gram.anchor
        sac = self.sac
        for i, batch in enumerate(batches):
            img = batch["img"].to(dev, non_blocking=True)
            gen = torch.Generator(device=dev)
            gen.manual_seed(_seed(e.seed, e.rank, step * n + i, 3))
            with torch.no_grad():
                t_img, view = single_view(img, e.aug, gen, color=bool(j["color_context"]), **self._photo_kw())
            hid = batch["hid"].to(dev, non_blocking=True)
            # 隠した位置（query.base が total なら全体の位置）の query.ratio だけを予測する（CAPI: 隠した位置の 5%．
            # ViT-L/16 で隠した 127 個から 7 個）
            sel, _, _ = self.query_rule()
            queries.append(select_queries(sel, hid, self.query_count(hid.shape[1])))
            keeps.append(batch["vis"].to(dev, non_blocking=True))
            views.append(view)
            # 目標（勾配なし）．MoE の振り分けは，評価と同じ隠さない画像を通す target encoder で記録する
            moe.teacher_recording(route_teacher)
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                feats.append(tb(t_img)["patch"])
            routes.append(moe.teacher_routes() if route_teacher else [])
            moe.teacher_recording(False)
            if anchor is not None:  # Gram anchoring の錨: 隠さない同じ画像の，student に見せる位置のパッチ（勾配なし）
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                    anchors.append(gather_tokens(anchor(t_img)["patch"], keeps[-1]))
            del img, t_img

        # 割り当て（位置の組は更新の番号だけから決め，全画像・全 GPU で同じ）．重心の損失の勾配はここで C と b に入る
        cpu_gen = torch.Generator().manual_seed(_seed(e.seed, step, 8))
        groups = position_groups(e.spec.grid ** 2, sk_groups(e.cfg, e.spec), cpu_gen)
        # 位置の崩壊の見張りの並べ替えの乱数は専用の Generator から引き，学習の乱数の流れを変えない
        pg = torch.Generator(device=dev)
        pg.manual_seed(_seed(e.seed, e.rank, step * n + n - 1, 7))
        t_patch = feats[0] if n == 1 else torch.cat(feats)
        res = self.clustering.assign_grouped(t_patch, groups, torch.cat(queries) if n > 1 else queries[0],
                                             stats=log_now, generator=pg)
        targets = res["targets"].split([q.shape[0] for q in queries])
        cent = res.pop("loss")
        del t_patch, res["targets"]
        # SACReg の射影は更新の番号だけから決め，勾配を蓄積する全回と全 GPU で同じにする
        proj = sac.projection(e.spec.width, e.seed, step, dev)

        micro = []
        for i in range(n):
            with e.no_sync(i, n):
                moe.start()
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    o = e.model(views[i], keeps[i], queries[i])
                main_img = cluster_prediction_loss(o["pred"], targets[i], float(j["temp_student"]),
                                                   compiled=self.clustering.compile)
                loss = main_img.mean()
                # SACReg: この回の全 GPU の標本を勾配つきで集めて，autocast の外で計算する
                h = o["ctx"]
                if proj is not None and sac.mode == "token":
                    samples = gather_rows(sac.token_samples(o["ctx_tokens"], e.seed, e.rank, step * n + i))
                elif proj is not None:
                    samples = h = gather_rows(h)
                sac_v = sac.loss(samples, proj) if proj is not None else None
                if sac_v is not None:
                    loss = loss + sac.weight * sac_v
                # 中ほどのブロックの SACReg（最後の出力と同じ位置の標本と射影．重みなしの RMSNorm で尺度をそろえる）
                layer_sac = []
                for t in o.get("ctx_layers", []):
                    r = sac.loss(gather_rows(sac.token_samples(_rms(t), e.seed, e.rank, step * n + i)), proj)
                    loss = loss + sac.weight * r
                    layer_sac.append(r)
                gram, w_gram = None, 0.0
                if anchor is not None:
                    gram = self.gram.loss(o["ctx_tokens"], anchors[i])
                    w_gram = self.gram.weight_at(step)
                    loss = loss + w_gram * gram
                aux, bal_layers = moe.loss()
                if aux is not None:
                    loss = loss + aux
                if not torch.isfinite(loss + cent):
                    raise FloatingPointError(f"損失が有限でない（ステップ {e.step}）")
                # 振り分けの記録は backward の前に写す（活性化の再計算が backward の中で足す記録は，負荷を数えるトークンを選ばない）
                moe.capture(caps)
                (loss / n).backward()
            parts = {"centroid": cent}
            if sac_v is not None:
                parts["sacreg"] = sac_v.detach()
                parts["sacreg_weighted"] = sac.weight * sac_v.detach()
            for blk, r in zip(sac.layers, layer_sac):
                parts[f"sacreg_block{blk}"] = r.detach()
            if gram is not None:
                parts["gram"] = gram.detach()
                parts["gram_weight"] = torch.tensor(w_gram, device=dev)
            out = {"loss": loss.detach() + cent, "main_img": main_img.detach(), "parts": parts,
                   "bal_layers": [v.detach() for v in bal_layers], "routes": routes[i], "batch": batches[i]}
            if log_now and i == n - 1:
                parts.update(res)  # clusters_used，pos_mi，pos_mi_shuffled
                out["t_out"] = {"patch": feats[i]}
                out["ctx"] = h.detach()  # 画像ごとの平均．sac_mode image で SACReg をかけるなら全 GPU の分，ほかはこの GPU の分
                out["tok_mean"] = o["ctx_tokens"].detach().float().mean((0, 1))  # この GPU の見せたトークンの平均
            micro.append(out)
            del o
        return micro

    def sync_grads(self) -> None:
        e = self.engine
        if e.world > 1:
            # クラスタの重心はデータ並列の外にあるので，勾配を GPU の間で平均する
            for p in self.clustering.parameters():
                if p.grad is not None:
                    dist.all_reduce(p.grad)
                    p.grad.div_(e.world)

    def after_ema(self) -> None:
        # ca.fix_centroid_norm: optimizer の更新の直後に C の各行を長さ 1 に書き戻す（SwAV の形．既定は何もしない）
        self.clustering.renormalize_()

    def after_clip(self, clip: float | None, step: int, log_now: bool) -> None:
        if clip is not None:
            # クラスタリングは予測の損失と別に最適化する（CAPI）．勾配の切り詰めも student と混ぜない
            torch.nn.utils.clip_grad_norm_(list(self.clustering.parameters()), clip)

    # ------------------------------------------------------------------ 評価と保存

    def used_temp(self, sc):
        return float(self.section["temp_teacher"])  # Sinkhorn-Knopp に入れる teacher の温度（一定）

    def run_facts(self) -> dict:
        """Sinkhorn-Knopp の位置の組の数，1 組のトークンの数（1 回の更新の枚数 × 1 組の位置の数），K，その比 B/K．"""
        e = self.engine
        n_pos = e.spec.grid ** 2
        groups = sk_groups(e.cfg, e.spec)
        per_group = e.batch * (n_pos // groups)
        k = int(self.section["n_clusters"])
        return {"sk_groups": groups, "sk_tokens_per_group": per_group, "n_clusters": k,
                "sk_tokens_per_cluster": per_group / k}

    @contextlib.contextmanager
    def probe_backbone(self):
        """途中の評価に渡す backbone: readout を一時的に pred にして teacher の predictor で束ねる（評価と同じ）．"""
        e = self.engine
        bb = e.teacher.backbone
        spec = bb.spec
        bb.spec, bb.pooler = dataclasses.replace(spec, readout="pred"), e.teacher.predictor
        try:
            yield bb
        finally:
            bb.spec, bb.pooler = spec, None

    def teacher_state(self) -> dict:
        return {"teacher": self.engine.teacher.state_dict(), "clustering": self.clustering.state_dict()}

    def load_teacher(self, d: dict) -> None:
        self._load_nets(d)
        self._load_clustering(d)

    def _load_nets(self, d: dict) -> None:
        e = self.engine
        if not any(k.startswith("predictor.") for k in d["teacher"]):
            # predictor を teacher に持たせる前のチェックポイント: target の側の predictor は student の predictor から始める
            e.teacher.predictor.load_state_dict(e.student.predictor.state_dict())
            e.teacher.backbone.load_state_dict(
                {k[len("backbone."):]: v for k, v in d["teacher"].items() if k.startswith("backbone.")})
        else:
            e.teacher.load_state_dict(d["teacher"])

    def _load_clustering(self, d: dict) -> None:
        missing, unexpected = self.clustering.load_state_dict(d["clustering"], strict=False)
        if unexpected or set(missing) - {"bias"}:  # bias を足す前のチェックポイントは bias を 0 から始める
            raise RuntimeError(f"クラスタリングの状態が合わない: 足りない {missing}，余分 {unexpected}")
