"""JEPA の系統の手法が共有する部品: 設定の検査（CAPI 型），student の網（``JEPANet``）と teacher の網（``TargetNet``），
隠し方の宣言（``METHOD_MASKS``）と予測する位置の選び方，層ごとの学習率の減衰，
凍結した teacher の読み込み（Gram anchoring の錨），1 回の更新の記録（``record_jepa``）．手法の流れは ``pathssl.methods.jepa_base`` の docstring．
"""

from __future__ import annotations

import math
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from pathssl.backbone import ViT, build_vit, capi_layout, check_pos, spec_from_dict
from pathssl.masking import N_PRED
from pathssl.methods.common import count, gpu_mem_gib
from pathssl.nn.mlp import MLP
from pathssl.nn.norm import LN_EPS, RMS_EPS
from pathssl.ssl import Predictor, stack_layers
from pathssl.ssl.predictor import PRED_POS, capi_predictor, pred_pos_grad_of, pred_pos_mem_of

JEPA_METHODS = ("ijepa", "capi")
# CAPI 型だけの値．共通の値では null にしてあり，既定値を持たない（与えていなければ学習を始めない）．「節.キー」は
# その節，キーだけのものは手法の節（ca）
CAPI_REQUIRED = ("mask.mask_ratio", "n_clusters", "temp_teacher", "temp_student", "sinkhorn_iters", "query.ratio",
                 "centroid_lr_scale", "pred_pos")


def _required(cfg: dict, m: str, key: str):
    sec, _, k = key.rpartition(".")
    return (cfg.get(sec or m) or {}).get(k), f"{sec or m}.{k}"


def check_capi_config(cfg: dict, spec) -> None:
    """CAPI 型の設定を確かめる．CAPI 型だけの値（``CAPI_REQUIRED``）が null なら止める（黙って既定値で学習しない）．
    軸として振る値（パッチ，プロトタイプの数 K，Sinkhorn-Knopp の位置の組，マスク率，予測の割合，温度）は値を縛らず，不正な
    組み合わせだけを止める: 組の数が位置の数を割り切る，1 組のトークンの数（1 回の更新の枚数 × 1 組の位置の数）が K 以上．
    predictor は CAPI の規則に従わせる: 幅と注意のヘッドの数を encoder にそろえ，深さを encoder の半分にする（4.1 節）．"""
    m = cfg["ssl"]["method"]
    if m != "ca":
        raise SystemExit(f"CAPI 型の設定ではない（ssl.method {m!r}）")
    j = cfg.get(m) or {}
    missing = [name for k in CAPI_REQUIRED for v, name in [_required(cfg, m, k)] if v is None]
    if missing:
        raise SystemExit(f"capi の設定に値がない（既定値は置いていない）: {', '.join(missing)}")
    if j["pred_pos"] not in PRED_POS:
        raise SystemExit(f"{m}.pred_pos は {' か '.join(PRED_POS)}: {j['pred_pos']!r}")
    try:  # model.pos と rope_* の組，model.pos: rope2d と pred_pos: rope2d の組，pred_pos_grad・pred_pos_mem
        check_pos(spec)
        pred_pos_grad_of(j, spec.pos)
        pred_pos_mem_of(j, spec.pos)
    except ValueError as e:
        raise SystemExit(str(e)) from None
    if (j.get("cluster_dtype") or "float32") not in ("float32", "bfloat16"):
        raise SystemExit(f"{m}.cluster_dtype は float32 か bfloat16: {j['cluster_dtype']}")
    ratio = cfg["query"]["ratio"]
    if not 0 < float(ratio) <= 1:
        raise SystemExit(f"query.ratio は 0 より大きく 1 以下: {ratio}")
    want = (spec.width, spec.depth // 2, spec.heads)
    got = (int(j["pred_dim"]), int(j["pred_depth"]), int(j["pred_heads"]))
    if got != want:
        raise SystemExit(f"capi の predictor の (幅, 深さ, ヘッドの数) は CAPI の規則で {want}: {got}")
    # Sinkhorn は位置の組ごとに，1 回の更新の全画像（全 GPU と勾配を蓄積する全回）のその組のトークンをまとめて均す．
    # すべてのプロトタイプにトークンを配れるよう，1 組のトークンの数をプロトタイプの数以上にする（CAPI は位置ごとで，
    # バッチ 16384 とプロトタイプ 16384 が同じ数）
    n_pos = spec.grid ** 2
    groups = sk_groups(cfg, spec)
    if n_pos % groups:
        raise SystemExit(f"{m}.sk_groups（{groups}）が位置の数 {n_pos} を割り切らない")
    per_group = int(cfg["optim"]["batch_size"]) * (n_pos // groups)
    if per_group < int(j["n_clusters"]):
        raise SystemExit(f"1 組のトークンの数（1 回の更新の枚数 × 1 組の位置の数 = {per_group}）がプロトタイプの数"
                         f"（{m}.n_clusters = {j['n_clusters']}）より少ない")


def layer_decay_fn(decay: float, depth: int):
    """層ごとの学習率の減衰（BEiT・DINOv2 の形）: パラメータの名前 → 倍率 decay^(depth + 1 − 層の番号)．層の番号は，
    backbone のパッチの埋め込み・位置埋め込み・register・CLS・隠し用のトークンが 0，ブロック i が i + 1，それ以外（backbone の
    最後の正規化，predictor，head，クラスタリングなど）が depth + 1（倍率 1）．"""
    stem = ("patch_embed", "pos_embed", "register_tokens", "cls_token", "mask_token")

    def scale(name: str) -> float:
        if not name.startswith("backbone."):
            return 1.0
        rest = name[len("backbone."):]
        if rest.startswith(stem):
            lid = 0
        elif rest.startswith("blocks."):
            lid = int(rest.split(".")[1]) + 1
        else:
            lid = depth + 1
        return decay ** (depth + 1 - lid)

    return scale


def sk_groups(cfg: dict, spec) -> int:
    """Sinkhorn-Knopp の位置の組の数（手法の節の ``sk_groups``．null なら位置の数で，位置ごとの方法）．"""
    g = (cfg.get(cfg["ssl"]["method"]) or {}).get("sk_groups")
    return spec.grid ** 2 if g is None else int(g)


# 1 画像で予測する位置の数: 隠した位置の ratio（切り上げ）．CAPI は 5% で，ViT-L/16 では隠した 127 個から 7 個
# （pathssl.masking.select の ceil．公開コードの式は int）
capi_n_pred = N_PRED["ceil"]

# 手法 → (既定の隠し方の名前，要るバッチのキー)．隠し方の名前と生成器の引数は設定の mask が与える
METHOD_MASKS: dict[str, tuple[str, tuple[str, ...]]] = {
    "capi": ("inverse", ("vis", "hid")),
    "ijepa": ("multiblock", ("ctx", "tgt")),
}
# 予測する位置の選び方と予測する数の式（CAPI 型: 隠した順の先頭）
CAPI_QUERY = ("first", "ceil")


def _ln(x: Tensor) -> Tensor:
    return F.layer_norm(x.float(), (x.shape[-1],), eps=LN_EPS)


def _rms(x: Tensor) -> Tensor:
    """重みなしの RMSNorm（CAPI の形の backbone の最後の正規化と同じ ε）．中ほどのブロックの出力を最後の出力と同じ尺度にする．"""
    return F.rms_norm(x.float(), (x.shape[-1],), eps=RMS_EPS)


class JEPANet(nn.Module):
    """student: backbone と predictor と CLS のヘッド（``ijepa``）．データ並列で 1 回の forward にまとめる．"""

    def __init__(self, backbone: ViT, method: str, j: dict, sac_layers=None):
        super().__init__()
        self.backbone = backbone
        self.method = method
        d, grid = backbone.spec.width, backbone.spec.grid
        self.skip = backbone.spec.n_prefix
        self.layers = list(j["layers"]) if method == "ijepa" else None
        dim, depth, heads = int(j["pred_dim"]), int(j["pred_depth"]), int(j["pred_heads"])
        if method == "ijepa":
            nl = len(self.layers) if self.layers else 1
            self.predictor = Predictor(d, dim, depth, heads, grid, n_layers_in=nl, n_layers_out=nl)
            self.predictor.checkpointing = bool(j.get("pred_checkpointing"))
            self.cls_head = MLP(d, int(j["cls_hidden"]))
        elif method == "capi":
            # backbone が rope2d なら，predictor は backbone の RoPE の部品をそのまま使う
            self.predictor = capi_predictor(d, grid, j, capi=capi_layout(backbone.spec),
                                            drop_path=backbone.spec.drop_path, spec=backbone.spec, rope=backbone.rope)
            # encoder なら真偽（偽なら predictor が足す位置を切り離す），sincos と rope2d なら None
            self.pred_pos_grad = pred_pos_grad_of(j, backbone.spec.pos)
        else:
            raise ValueError(f"JEPA の方法が不明: {method!r}")
        # 最後の出力のほかに SACReg をかけるブロック（capi だけ．reg.sac.layers．SACReg.from_config が確かめる）
        self.sac_layers = [int(i) for i in (sac_layers or [])] if method == "capi" else []

    def forward(self, x: Tensor, keep: Tensor, query: Tensor) -> dict[str, Tensor]:
        """x は student の画像，keep (B, K) は見せるパッチの番号，query は予測する位置（ijepa は (B, T, Nt)，capi は (B, P)）．"""
        sk = self.skip
        if self.method == "ijepa":
            o = self.backbone(x, keep=keep, layers=self.layers)
            ctx = stack_layers([h[:, sk:] for h in o["layers"]])
            prefix = stack_layers([h[:, :sk] for h in o["layers"]])
            return {"pred": self.predictor(ctx, keep, query, prefix=prefix), "cls_pred": self.cls_head(o["cls_token"]),
                    "cls": o["cls_token"], "ctx": o["patch"].mean(1)}
        o = self.backbone(x, keep=keep, layers=self.sac_layers or None)
        prefix = o["prefix"]
        # ctx は SACReg と記録に使う見えるパッチの出力の画像ごとの平均（float32 で平均する），ctx_tokens はそのトークン
        out = {"pred": self.predictor(o["patch"], query, prefix=prefix, **self._pred_pos_kw(x, keep, query, o)),
               "ctx": o["patch"].float().mean(1), "ctx_tokens": o["patch"]}
        if self.sac_layers:  # 中ほどのブロックの直後の見せたパッチ（正規化する前．CLS と register を除く）
            out["ctx_layers"] = [h[:, sk:] for h in o["layers"]]
        return out

    def _pred_pos_kw(self, x: Tensor, keep: Tensor, query: Tensor, o: dict) -> dict[str, Tensor]:
        """capi の predictor に渡す位置の引数（predictor の位置の部品が決める．``rope2d`` は予測する位置 query の座標と，
        student の encoder が回した記憶の座標．足す型の位置は ``pathssl.ssl.cross_pos``．``pred_pos_grad`` は encoder の位置
        埋め込みを使う位置だけが使う）．"""
        return self.predictor.pos.forward_kwargs(self.backbone, x, keep, query, o, self.pred_pos_grad)


class TargetNet(nn.Module):
    """評価に使う backbone（student の EMA）．保存する ``teacher`` のキーが ``backbone.*`` になるように包む．
    ``capi`` では predictor の EMA も持つ（キーは ``predictor.*``．評価で画像全体の表現を束ねる）．"""

    def __init__(self, backbone: ViT, predictor: nn.Module | None = None):
        super().__init__()
        self.backbone = backbone
        self.predictor = predictor


def load_frozen_backbone(path: str | Path, device: torch.device) -> ViT:
    """``teacher_*.pt`` の backbone を読み，凍結して返す（Gram anchoring の錨）．"""
    d = torch.load(path, map_location="cpu", weights_only=False)
    vit = build_vit(spec_from_dict(d["config"]["model"]))
    sd = {k[len("backbone."):]: v for k, v in d["teacher"].items() if k.startswith("backbone.")}
    vit.load_state_dict(sd, strict=True)
    vit.requires_grad_(False)
    return vit.eval().to(device)


def record_jepa(self, micro: list[dict], sc, total_norm, gnorms, moe_stats, log_now) -> None:
    """1 回の更新の記録．損失は勾配を蓄積した回の平均，グループごとの表と振り分けはすべての回を数え，
    特徴の潰れの指標は最後の回の出力で測る．self は学習器（``rec``，``clip``，``spec``，``groups``，``device``，
    ``groups_of``，``n_groups``，``record_routes``，``record_moe``，``student`` を読む）．記録の名前は変えない．"""
    r = self.rec
    mean = lambda xs: torch.stack(xs).mean()  # noqa: E731
    r.add("loss/total", mean([x["loss"].detach() for x in micro]))
    r.add("loss/jepa", mean([x["main_img"].mean() for x in micro]))
    extra = sorted(k for k in micro[0]["parts"] if k.startswith(("sacreg_block", "gram")))
    for k in ("cls", "var", "cov", "centroid", "ctx_var", "ctx_cov", "ctx_sim", "sacreg", "sacreg_weighted", *extra):
        if k in micro[0]["parts"]:
            r.add(f"loss/{k}", mean([x["parts"][k] for x in micro]))
    if micro[0]["bal_layers"]:
        bal = [mean(list(v)) for v in zip(*[x["bal_layers"] for x in micro])]
        r.add("loss/moe_aux", torch.stack(bal).sum())
        for (i, _), v in zip(self.student.backbone.moe_layers(), bal):
            r.add(f"loss/moe_aux/b{i:02d}", v)
    for k, v in sc.items():
        r.add(f"sched/{k}", v)
    r.add("grad/total_norm", total_norm)
    if self.clip is not None:
        r.add("grad/clipped", (total_norm > self.clip).float())
    for k, v in gnorms.items():
        r.add(f"grad/norm/{k}", v)

    for x in micro:
        g = self.groups_of(x["batch"])
        main_img = x["main_img"].float()
        for kind in ("mag", "project"):
            n = self.n_groups[kind]
            r.add_table(f"loss_jepa_by_{kind}", torch.zeros(n, device=self.device).index_add_(0, g[kind], main_img))
            r.add_table(f"n_by_{kind}", count(g[kind], n))
        if x["routes"]:
            self.record_routes(x["routes"], g, main_img.shape[0])

    if log_now:
        last = micro[-1]
        parts, t_out = last["parts"], last["t_out"]
        with torch.no_grad():
            if "copy_ratio" in parts:
                r.add("collapse/copy_ratio", parts["copy_ratio"])
            if "clusters_used" in parts:
                r.add("collapse/clusters_used", parts["clusters_used"])
            if "pos_mi" in parts:
                # I(位置; 割り当て) と基準値（nats）．excess = I − 基準値，excess_frac はそれを log(N) で割ったもの．
                # 位置ごとの Sinkhorn では I ≈ 0 で excess は負になる（見方は position_information の docstring）
                excess = parts["pos_mi"] - parts["pos_mi_shuffled"]
                r.add("collapse/pos_mi", parts["pos_mi"])
                r.add("collapse/pos_mi_shuffled", parts["pos_mi_shuffled"])
                r.add("collapse/pos_mi_excess", excess)
                r.add("collapse/pos_mi_excess_frac", excess / math.log(self.spec.grid ** 2))
            if "ctx_std" in parts:
                r.add("collapse/ctx_std", parts["ctx_std"])
            if "patch" in t_out:
                p = _ln(t_out["patch"])
                within = (p - p.mean(1, keepdim=True)).square().mean()
                total = (p - p.mean((0, 1), keepdim=True)).square().mean()
                r.add("collapse/within_image_var_frac", within / total.clamp_min(1e-12))
                # target encoder の出力の，別の画像どうしの cos: パッチを正規化し，バッチの中で 1 つずらした別の画像の
                # 同じ位置との内積の平均（全パッチに共通する成分が育つと 1 に近づく）
                z = F.normalize(t_out["patch"].float(), dim=-1)
                r.add("collapse/cross_image_cos", (z * z.roll(1, 0)).sum(-1).mean())
            if "ctx" in last:
                h = last["ctx"].float()
                # 画像ごとの平均 h のノルムの 2 乗の平均（CAPI の形の backbone はトークンのノルムの 2 乗が D なので，D に近づくほど
                # 同じ画像のパッチが一様）と，見せたトークン全体の平均ベクトルのノルムの 2 乗（全トークンに共通の成分）
                r.add("collapse/h_sqnorm", h.square().sum(-1).mean())
            if "tok_mean" in last:
                r.add("collapse/token_mean_sqnorm", last["tok_mean"].square().sum())
            if "cls" in last:
                z = F.normalize(last["cls"].float(), dim=-1)
                r.add("collapse/cls_std", z.std(0).mean())
            pn = {k: torch.linalg.vector_norm(torch.stack(torch._foreach_norm(ps))) for k, ps in self.groups.items()}
            for k2, v in pn.items():
                r.add(f"weight/norm/{k2}", v)
            self.record_moe(moe_stats)
        r.add("speed/gpu_mem_gib", gpu_mem_gib(self.device))
