"""学習の設定の型（``version: 2``）と検査．

節ごとに dataclass を置き，既定値・型・値の範囲を書く．
``validate`` は読み込んだ設定のすべての階層で，知らないキー，型，値の範囲を確かめて止める．型の決まらない節は，その値を
受け取る側の表で確かめる: ``model``（``pathssl.backbone.ViTSpec``），``augment``（``pathssl.train.augment.AugmentSpec``），
手法の節の ``indep_aug``（``PhotoSpec``），``mask``（``pathssl.masking`` の登録の表．``kind`` と生成器の引数）．
手法の値は手法の名前の節（``ca``，``ijepa``．``METHOD_SECTIONS``）に置き，使う手法の節だけを持つ．
"""

from __future__ import annotations

import copy
import dataclasses
import types
import typing
from dataclasses import dataclass, field
from typing import Any, Union

VERSION = 2


class ConfigError(ValueError):
    """設定の誤り（知らないキー，型，値の範囲）．"""


def as_current(cfg: dict[str, Any]) -> dict[str, Any]:
    """設定（最上位に ``version: 2``）の写し．``version`` が違えば ``ConfigError``．元の辞書は変えない．"""
    if cfg.get("version") != VERSION:
        raise ConfigError(f"設定の version が {VERSION} でない: {cfg.get('version')!r}")
    return copy.deepcopy(cfg)


def _f(default, *, choices: tuple | None = None, ge=None, gt=None, le=None, lt=None, length: int | None = None):
    """既定値と検査（choices: 取れる値，ge・gt・le・lt: 数の範囲，length: 列の長さ）を持つ項目．"""
    meta = {k: v for k, v in dict(choices=choices, ge=ge, gt=gt, le=le, lt=lt, length=length).items() if v is not None}
    if isinstance(default, (list, dict)):
        return field(default_factory=lambda d=default: list(d) if isinstance(d, list) else dict(d), metadata=meta)
    return field(default=default, metadata=meta)


@dataclass
class SslConfig:
    """手法の名前と，DINO＋iBOT の値．"""
    method: str | None = _f(None)  # ca，dino，ijepa（pathssl.methods.registry）．学習では必ず与える
    out_dim: int = _f(16384, gt=0)
    head_hidden: int = _f(2048, gt=0)
    head_bottleneck: int = _f(384, gt=0)
    student_temp: float = _f(0.1, gt=0)
    teacher_temp: list[float] = _f([0.04, 0.07], length=2)
    teacher_temp_warmup: float = _f(0.3, ge=0, le=1)
    center_momentum: float = _f(0.9, ge=0, le=1)
    ibot_weight: float = _f(1.0, ge=0)
    kde_weight: float = _f(0.05, ge=0)
    kde_kappa: float = _f(5.0, gt=0)
    # teacher の出力の割り当て: centering（DINO と iBOT．中心を引いて softmax）か sinkhorn（DINOv2．Sinkhorn-Knopp をバッチに）
    teacher_norm: str = _f("centering", choices=("centering", "sinkhorn"))
    sinkhorn_iters: int = _f(3, gt=0)  # teacher_norm が sinkhorn のときの反復の数（DINOv2 は 3）


@dataclass
class QueryConfig:
    """隠した位置のうち予測する位置（CAPI 型だけ）: 選び方，予測する数の式，割合．"""
    select: str = _f("first")  # pathssl.masking.SELECTORS
    count: str = _f("ceil")  # pathssl.masking.N_PRED
    ratio: float | None = _f(None, gt=0, le=1)
    base: str = _f("hidden", choices=("hidden", "total"))  # 予測する数の基: 隠した位置の数か，全体の位置の数（grid²）


@dataclass
class OptimConfig:
    batch_size: int = _f(256, gt=0)
    accum_steps: int = _f(1, ge=1)
    total_samples: int = _f(25000000, gt=0)
    lr: float = _f(5.0e-4, gt=0)
    lr_scaling_base: int | None = _f(256, gt=0)
    min_lr: float = _f(1.0e-6, ge=0)
    # 学習率と EMA の係数の予定の式: default（warmup は step / warmup）か capi（CAPI の公開コードの WarmupThenCosine．
    # warmup は step / (warmup − 1)，総数の後は最後の値．pathssl.train.engine.CapiSchedules）
    schedule: str = _f("default", choices=("default", "capi"))
    warmup: float = _f(0.1, ge=0, le=1)
    lr_truncate_cos: float = _f(1.0, gt=0, le=1)
    weight_decay: list[float] = _f([0.04, 0.4], length=2)
    ema: list[float] = _f([0.996, 1.0], length=2)
    wd_schedule: str = _f("cosine", choices=("cosine", "linear"))
    ema_schedule: str = _f("cosine", choices=("cosine", "linear", "lr"))
    ema_warmup_start: float = _f(1.0, ge=0, le=1)  # schedule が capi で ema_schedule が cosine のときの warmup の始めの EMA の係数
    ema_lr_scale: float = _f(1.0, ge=0)
    ema_lr_power: float = _f(1.0, gt=0)
    betas: list[float] = _f([0.9, 0.999], length=2)
    eps: float = _f(1.0e-8, gt=0)
    clip_grad: float | None = _f(3.0, gt=0)
    warmup_start: float = _f(0.0, ge=0, le=1)
    cooldown_start: int | None = _f(None, ge=0)
    cooldown_samples: int | None = _f(None, gt=0)
    cooldown_ema: str = _f("hold", choices=("hold", "lr"))
    router_weight_decay: float | None = _f(None, ge=0)
    fixed_weight_decay: float | None = _f(None, ge=0)
    wd_rule: str = _f("default", choices=("default", "capi"))
    norm_wd_scale: float | None = _f(None, ge=0)
    freeze_last_layer: float = _f(0.01, ge=0, le=1)
    compile: bool = _f(True)
    grad_checkpointing: int | bool = _f(0, ge=0)
    layer_decay: float | None = _f(None, gt=0, le=1)


@dataclass
class ViewConfig:
    """JEPA の系統の手法の節の共通の値（入力の揺らぎ，predictor の大きさ）．"""
    color_context: bool = _f(True)  # student の側の画像にだけ色の揺らぎとグレースケール化をかける
    indep_aug: dict | None = _f(None)  # pathssl.train.augment.PhotoSpec のキー（ca と ijepa だけ）
    pred_dim: int = _f(192, gt=0)
    pred_depth: int = _f(6, gt=0)
    pred_heads: int = _f(6, gt=0)
    patch_embed_lr_scale: float = _f(1.0, ge=0)


@dataclass
class IjepaConfig(ViewConfig):
    """I-JEPA（ijepa）．"""
    pred_checkpointing: bool = _f(False)
    layers: list[int] = _f([2, 5, 8, 11])
    loss: str = _f("l2", choices=("l1", "l2"))
    cls_weight: float = _f(1.0, ge=0)
    cls_hidden: int = _f(2048, gt=0)


@dataclass
class CapiConfig(ViewConfig):
    """CAPI 型（ca）の共通の値: predictor の位置とクラスタリング．"""
    pred_pos: str | None = _f(None, choices=("sincos", "encoder", "rope2d"))
    pred_pos_grad: bool | None = _f(None)
    pred_pos_mem: bool | None = _f(None)
    n_clusters: int | None = _f(None, gt=0)
    temp_teacher: float | None = _f(None, gt=0)
    temp_student: float | None = _f(None, gt=0)
    centroid_lr_scale: float | None = _f(None, ge=0)
    centroid_wd_scale: float | None = _f(None, ge=0)
    sk_groups: int | None = _f(None, gt=0)
    cluster_dtype: str = _f("float32", choices=("float32", "bfloat16"))
    compile_clustering: bool = _f(False)


@dataclass
class CaConfig(CapiConfig):
    """CAPI 型（ca）．"""
    sinkhorn_iters: int | None = _f(None, ge=0)
    # C の行の長さと student の head の g を 1 に固定する（logit が cos / 温度になり，温度だけが鋭さを決める）．
    # 既定は公開コードの形（どちらも学習する）
    fix_centroid_norm: bool = _f(False)
    fix_head_g: bool = _f(False)


# 手法 → その手法の節の型（dino は手法の節を持たない．DINO の値は ssl）
METHOD_SECTIONS: dict[str, type] = {"ca": CaConfig, "ijepa": IjepaConfig}


@dataclass
class MoEAuxConfig:
    weight: float = _f(0.01, ge=0)


@dataclass
class SacConfig:
    weight: float = _f(0.0, ge=0)
    mode: str = _f("image", choices=("image", "token"))
    tokens_per_image: int = _f(16, gt=0)
    dim: int = _f(128, gt=0)
    eps: float = _f(1.0e-4, gt=0)
    layers: list[int] = _f([])


@dataclass
class GramConfig:
    weight: float = _f(0.0, ge=0)
    anchor: str | None = _f(None)
    start: int = _f(0, ge=0)
    warmup: int = _f(0, ge=0)


@dataclass
class VicregConfig:
    var_weight: float = _f(0.025, ge=0)
    cov_weight: float = _f(0.001, ge=0)
    ctx_var_weight: float = _f(0.0, ge=0)
    ctx_cov_weight: float = _f(0.0, ge=0)
    ctx_sim_weight: float = _f(0.0, ge=0)
    gather: bool = _f(True)


@dataclass
class RegConfig:
    """正則化（pathssl.methods.regularizers）．"""
    moe_aux: MoEAuxConfig = field(default_factory=MoEAuxConfig)
    sac: SacConfig = field(default_factory=SacConfig)
    gram: GramConfig = field(default_factory=GramConfig)
    vicreg: VicregConfig = field(default_factory=VicregConfig)


@dataclass
class DataConfig:
    mag_probs: list[float] = _f([0.2, 0.4, 0.2, 0.2], length=4)
    workers: int = _f(8, ge=0)
    # 全 GPU のワーカーの合計（null なら GPU ごとに workers）．与えると GPU の番号の若い順に 1 つずつ多く配る
    # （例: 8 を 3 GPU で 3・3・2）．GPU の数を変えて再開しても，合計が同じならデータの流れが続く
    workers_total: int | None = _f(None, ge=1)
    prefetch: int = _f(2, ge=1)


@dataclass
class LogConfig:
    scalar_every: int = _f(10, gt=0)
    # 記録する予定の値（sched/*）: used は手法が使う値だけ（weight decay は fixed_weight_decay があればその値，温度は手法の
    # teacher の温度．使わない温度は記録しない），all は予定の表のすべて
    sched_record: str = _f("used", choices=("used", "all"))
    window: int = _f(100, gt=0)
    probe_every: int = _f(250000, gt=0)
    probe_iters_every: int = _f(1000000, gt=0)
    ckpt_every: int = _f(1000000, gt=0)
    keep_full: int = _f(2, ge=0)
    teacher_every: int | None = _f(None, gt=0)
    keep_full_every: int | None = _f(None, gt=0)
    offload: bool = _f(False)  # 空きが offload_min_free_gb を下回ったら古い full を paths.offload へ逃がす
    offload_dir: str | None = _f(None)  # 逃がす先を直に与える（paths.offload の代わり）
    offload_min_free_gb: float = _f(200, ge=0)
    probe_extra_every: int | None = _f(None, gt=0)


@dataclass
class ProbeExtraConfig:
    label_sizes: list[int] = _f([224])
    label_mag: str = _f("20x", choices=("20x", "40x"))  # 症例のラベルの集合の倍率（pathssl.eval.label_set）
    label_per_group: int | None = _f(None, gt=0)
    case_k: int = _f(10, gt=0)
    nuclei_folds: list | None = _f(None)
    nuclei_size: int = _f(224, gt=0)
    nuclei_n_crops: int = _f(8, gt=0)
    nuclei_dihedral: list[int] = _f([0, 5])
    nuclei_n_pixels: int = _f(64, gt=0)
    nuclei_c: list[float] = _f([3.7e-5, 1.4e-3, 5.2e-2, 1.93])
    segpath_name: str = _f("segpath_smooth")
    segpath_c: list[float] = _f([1.0e-3, 5.2e-2, 1.93])
    segpath_max_iter: int = _f(300, gt=0)
    segpath_batch: int = _f(64, gt=0)
    # 評価のデータ（固定したタイル，症例のラベル，SegPath）をファイルの写像のまま持つ（pin しない．同じ計算機の学習のプロセスが
    # ページキャッシュの 1 つを共有する．値は変わらない）
    mmap: bool = _f(False)


@dataclass
class PathsConfig:
    data_root: str | None = _f(None)
    reserved: str | None = _f(None)  # 事前学習から除くスライドの一覧（CSV．列 slide_ids）．null なら除かない
    runs: str | None = _f(None)
    probe: str | None = _f(None)
    probe_labels: str | None = _f(None)
    probe_nuclei: str | None = _f(None)
    probe_segpath: str | list[str] | None = _f(None)  # 1 つのファイル（名前は probe_extra.segpath_name）か，課題ごとのファイルの列
    offload: str | None = _f(None)  # log.offload で古い full を逃がす先


@dataclass
class TrainConfig:
    version: int = _f(VERSION, choices=(VERSION,))
    name: str | None = _f(None)
    seed: int = _f(0, ge=0)
    model: dict = _f({"preset": "D12"})  # pathssl.backbone.ViTSpec の項目と preset
    ssl: SslConfig = field(default_factory=SslConfig)
    mask: dict | None = _f(None)  # {kind: 隠し方の名前，<生成器の引数>: 値}．null なら手法の既定
    query: QueryConfig | None = _f(None)
    optim: OptimConfig = field(default_factory=OptimConfig)
    # 手法の節（使う手法の節だけを持つ．読み込みが既定値で埋める）
    ca: CaConfig | None = _f(None)
    ijepa: IjepaConfig | None = _f(None)
    reg: RegConfig = field(default_factory=RegConfig)
    data: DataConfig = field(default_factory=DataConfig)
    augment: dict = _f({})  # pathssl.train.augment.AugmentSpec の項目
    log: LogConfig = field(default_factory=LogConfig)
    probe_extra: ProbeExtraConfig = field(default_factory=ProbeExtraConfig)
    paths: PathsConfig = field(default_factory=PathsConfig)
    config_files: list[str] = _f([])  # 読み込んだファイル（読み込みが足す）


def defaults() -> dict[str, Any]:
    """既定の設定（辞書．手法の節は null）．"""
    return dataclasses.asdict(TrainConfig())


def section_defaults(method: str) -> dict[str, Any] | None:
    """手法の節の既定値（dino と null は None）．"""
    cls = METHOD_SECTIONS.get(method)
    return None if cls is None else dataclasses.asdict(cls())


def key_tree() -> dict[str, Any]:
    """読み込みでキーを確かめる木（既定値に，すべての手法の節と ``query`` の節の既定値を入れたもの）．"""
    tree = defaults()
    for m in METHOD_SECTIONS:
        tree[m] = section_defaults(m)
    tree["query"] = dataclasses.asdict(QueryConfig())  # 既定は null の節（CAPI 型だけ）．キーは型の表で確かめる
    return tree


# ---------------------------------------------------------------------------- 検査


def _hints(cls) -> dict[str, Any]:
    return typing.get_type_hints(cls)


def _is_dc(tp) -> bool:
    return isinstance(tp, type) and dataclasses.is_dataclass(tp)


def _options(tp) -> tuple:
    if typing.get_origin(tp) in (Union, types.UnionType):
        return typing.get_args(tp)
    return (tp,)


def _type_ok(v, tp) -> bool:
    if tp is type(None):
        return v is None
    if tp is Any:
        return True
    if _is_dc(tp):
        return isinstance(v, dict)
    origin = typing.get_origin(tp) or tp
    if origin is bool:
        return isinstance(v, bool)
    if origin is int:
        return isinstance(v, int) and not isinstance(v, bool)
    if origin is float:
        return isinstance(v, (int, float)) and not isinstance(v, bool)
    if origin is str:
        return isinstance(v, str)
    if origin in (list, tuple):
        if not isinstance(v, (list, tuple)):
            return False
        args = typing.get_args(tp)
        return not args or all(_type_ok(x, args[0]) for x in v)
    if origin is dict:
        return isinstance(v, dict)
    return isinstance(v, origin)


def _check_value(where: str, v, f: dataclasses.Field, tp) -> None:
    if not any(_type_ok(v, t) for t in _options(tp)):
        raise ConfigError(f"{where} の型が違う（{tp}）: {v!r}")
    if v is None or isinstance(v, bool):
        return
    m = f.metadata
    if "choices" in m and v not in m["choices"]:
        raise ConfigError(f"{where} は {' か '.join(map(str, m['choices']))}: {v!r}")
    if "length" in m and isinstance(v, (list, tuple)) and len(v) != m["length"]:
        raise ConfigError(f"{where} は {m['length']} 個の列: {v!r}")
    if isinstance(v, (int, float)):
        for key, ok, word in (("ge", lambda a, b: a >= b, "以上"), ("gt", lambda a, b: a > b, "より大きい"),
                              ("le", lambda a, b: a <= b, "以下"), ("lt", lambda a, b: a < b, "より小さい")):
            if key in m and not ok(v, m[key]):
                raise ConfigError(f"{where} は {m[key]} {word}: {v!r}")


def check_section(cls, d: dict, where: str) -> None:
    """節 ``d`` を dataclass ``cls`` の項目と比べる（知らないキー，型，値の範囲．入れ子の dataclass も確かめる）．"""
    if not isinstance(d, dict):
        raise ConfigError(f"{where} は辞書: {d!r}")
    hints = _hints(cls)
    fields = {f.name: f for f in dataclasses.fields(cls)}
    unknown = sorted(set(d) - set(fields))
    if unknown:
        raise ConfigError(f"{where or '設定'} に知らないキー: {[f'{where}.{k}' if where else k for k in unknown]}")
    for k, v in d.items():
        tp = hints[k]
        at = f"{where}.{k}" if where else k
        sub = next((t for t in _options(tp) if _is_dc(t)), None)
        if sub is not None and isinstance(v, dict):
            check_section(sub, v, at)
            continue
        _check_value(at, v, fields[k], tp)


def _check_open(cfg: dict) -> None:
    """型の決まらない節を，値を受け取る側の表で確かめる．"""
    from pathssl.backbone import spec_from_dict
    from pathssl.masking import MASKS
    from pathssl.masking.registry import ARG_TYPES
    from pathssl.train.augment import AugmentSpec, PhotoSpec

    try:
        spec_from_dict(cfg.get("model") or {})
    except (ValueError, TypeError, KeyError) as e:
        raise ConfigError(f"model: {e}") from None
    aug = cfg.get("augment") or {}
    unknown = sorted(set(aug) - {f.name for f in dataclasses.fields(AugmentSpec)})
    if unknown:
        raise ConfigError(f"augment に知らないキー: {unknown}")
    for m in METHOD_SECTIONS:
        ia = (cfg.get(m) or {}).get("indep_aug")
        if ia is not None:
            unknown = sorted(set(ia) - {f.name for f in dataclasses.fields(PhotoSpec)})
            if unknown:
                raise ConfigError(f"{m}.indep_aug に知らないキー: {unknown}")
    mask = cfg.get("mask")
    if mask is not None:
        kind = mask.get("kind")
        if kind not in MASKS:
            raise ConfigError(f"mask.kind は {' か '.join(sorted(MASKS))}: {kind!r}")
        extra = sorted(set(mask) - {"kind"} - set(MASKS[kind].args))
        if extra:
            raise ConfigError(f"mask: 隠し方 {kind!r} は引数 {extra} を受け取らない（受け取るのは {list(MASKS[kind].args)}）")
        for k, v in mask.items():
            if k != "kind" and v is not None and not _arg_ok(v, ARG_TYPES[k]):
                raise ConfigError(f"mask.{k} の型が違う（{ARG_TYPES[k].__name__}）: {v!r}")
        if MASKS[kind].check is not None:  # 隠し方ごとの値の確かめ（市松の roll など）
            try:
                MASKS[kind].check({k: ARG_TYPES[k](v) for k, v in mask.items() if k != "kind" and v is not None})
            except ValueError as e:
                raise ConfigError(f"mask: {e}") from None
    query = cfg.get("query")
    if query is not None:
        from pathssl.masking import N_PRED, SELECTORS

        if query.get("select") not in SELECTORS:
            raise ConfigError(f"query.select は {' か '.join(sorted(SELECTORS))}: {query.get('select')!r}")
        if query.get("count") not in N_PRED:
            raise ConfigError(f"query.count は {' か '.join(sorted(N_PRED))}: {query.get('count')!r}")


def _arg_ok(v, conv) -> bool:
    if conv is bool:
        return isinstance(v, bool)
    if conv is tuple:
        return isinstance(v, (list, tuple))
    if conv is int:
        return isinstance(v, int) and not isinstance(v, bool)
    if conv is float:
        return isinstance(v, (int, float)) and not isinstance(v, bool)
    return True


def validate(cfg: dict[str, Any]) -> None:
    """設定を確かめる（すべての階層の知らないキー，型，値の範囲）．誤りは ``ConfigError``．"""
    if cfg.get("version") != VERSION:
        raise ConfigError(f"設定の version が {VERSION} でない: {cfg.get('version')!r}")
    check_section(TrainConfig, cfg, "")
    _check_open(cfg)
