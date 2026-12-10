"""学習の系統ごとの回帰の基準（``tests/golden/``）を作り，比べる部品．

1 つの系統は，``tests/fixtures/train/*.yaml``（または ``configs/train/base.yaml``）を読み，大きさだけを小さくした設定
（``shrink_overrides``）と，CPU・float32 で回すための上書き（``CPU_OVERRIDES``）を重ねたもの．固定の乱数の種から学習器を作り，合成のバッチで 3 回更新して，次を記録する．

- 初期の重みと 3 回の後の重み（student，teacher，クラスタリング，DINO の中心．キーごと）と，更新の差（後 − 初期）
- 3 回の更新の記録（``rec.add`` のスカラーと ``rec.add_table`` の表．損失，勾配のノルム，見張りの値など．``speed/`` は除く）
- 3 回の後の AdamW の状態（パラメータの名前ごとのモーメントと step）と，名前ごとの実際の lr・weight decay・倍率
- 3 回の後の teacher を保存して，評価の読み込みの経路（``EVAL_PATHS``）で読んだ出力（全体）と，経路どうしの一致・不一致

値は ``digest`` で，ハッシュ（ビット単位の一致を見る）と要約（和，絶対値の和と最大．別の CPU で数値がずれたときに，
近いが違うのか，違うのかを分けて出す）にする．
"""

from __future__ import annotations

import contextlib
import dataclasses
import hashlib
import json
import platform
import tempfile
from collections.abc import Iterator
from pathlib import Path

import torch

from tests.support.trainers import algo_of, capture_records, load_cfg, make_trainer, method_name_of, synthetic

GOLDEN_DIR = Path(__file__).resolve().parents[1] / "golden"
FORMAT = 2
N_STEPS = 3
THREADS = 1  # 行列の積の和の順を計算機によらずそろえる
HASH_CHARS = 24

# 小さくした大きさ: 幅 32，ヘッド 2，深さ 4，格子 7 × 7（Sinkhorn-Knopp の 7 組が位置の数を割り切る）
WIDTH, HEADS, DEPTH, GRID, LOCAL_GRID = 32, 2, 4, 7, 3
BATCH = 8

# CPU・float32 で回すための上書き（大きさではないが，GPU なしで決まった値を出すのに要る）
CPU_OVERRIDES = ("optim.compile=false", "log.scalar_every=1", "log.probe_extra_every=null")
CPU_OVERRIDES_CA = ("ca.compile_clustering=false", "ca.cluster_dtype=float32")


@dataclasses.dataclass(frozen=True)
class Family:
    files: tuple[str, ...]
    extra: tuple[str, ...] = ()
    needs: str | None = None  # "anchor"（Gram の錨に ca_d の teacher）
    current: bool = False  # 真なら共通の値（configs/train/base.yaml）に files を重ねる


ROPE_CA = ("model.pos=rope2d", "model.rope_max_freq=7.0", "model.rope_min_freq=7.0e-4",
           "model.rope_register_coords=edge", "model.rope_scale_reg_to_visible=true", "ca.pred_pos=rope2d",
           "model.drop_path=0.2")

FAMILIES: dict[str, Family] = {
    # CAPI 型（CA）
    "ca_d": Family(("ca-d-s12-227m.yaml",)),
    "ca_d_accum2": Family(("ca-d-s12-227m.yaml",), ("optim.accum_steps=2",)),
    "ca_m": Family(("ca-m-s12-227m.yaml",)),
    "ca_d12_cls": Family(("ca-d12.yaml",)),  # capi でない backbone（CLS を持つ）の古い CA
    "ca_m12_plus": Family(("ca-m12-plus.yaml",)),
    # これからの既定の組: 公開コードの RoPE（register も回す）と drop_path 0.2
    "ca_d_rope": Family(("ca-d-s12-227m.yaml",), ROPE_CA),
    "ca_m_rope": Family(("ca-m-s12-227m.yaml",), ROPE_CA),
    # 位置ごとの Sinkhorn-Knopp（sk_groups null）とパッチ 14
    "ca_d_rope_p14_possk": Family(("ca-d-s12-227m.yaml",), (*ROPE_CA, "model.patch=14", "ca.sk_groups=null")),
    # 記録を間引く（log.scalar_every 2: 1 回目と 3 回目は見張りの値を計算しない）
    "ca_m_se2": Family(("ca-m-s12-227m.yaml",), ("log.scalar_every=2",)),
    # 軸にする値を yaml と違う値にした組（値を読まずに定数を書く誤りを捕まえる）: マスク率，予測の割合，温度，
    # Sinkhorn-Knopp の回数，プロトタイプの数，位置の組の数，パッチ．格子は 8 × 8（組の数 4 と 16 が位置の数を割り切る）
    "ca_d_axes": Family(("ca-d-s12-227m.yaml",), (
        "model.patch=8", "model.img_size=64", "augment.global_size=64", "mask.mask_ratio=0.5", "query.ratio=0.1",
        "ca.temp_teacher=0.05", "ca.temp_student=0.1", "ca.sinkhorn_iters=4", "ca.n_clusters=24",
        "ca.sk_groups=4")),
    "ca_d_rope_axes": Family(("ca-d-s12-227m.yaml",), (
        *ROPE_CA, "model.patch=8", "model.img_size=64", "augment.global_size=64", "mask.mask_ratio=0.75",
        "query.ratio=0.2", "ca.temp_teacher=0.07", "ca.temp_student=0.15", "ca.sinkhorn_iters=2",
        "ca.n_clusters=20", "ca.sk_groups=16")),
    "ca_d_sac": Family(("ca-d-s12-227m-sac.yaml",)),
    "ca_d_sactok": Family(("ca-d-s12-227m-sactok-b0119.yaml",)),
    "ca_m_sactok": Family(("ca-m-s12-227m-sactok-b010.yaml",)),
    "ca_d_sactok_aug": Family(("ca-d-s12-227m-sactok-b0119.yaml", "ca-d-s12-227m-sactok-b0119-aug.yaml")),
    "ca_d_sactok_gram": Family(("ca-d-s12-227m-sactok-b0119.yaml",),
                               ("reg.gram.weight=1.0", "reg.gram.start=0", "reg.gram.warmup=16"), needs="anchor"),
    # DINO と iBOT
    "di_d12": Family(("d12.yaml",)),
    "di_m12": Family(("m12.yaml",)),
    "di_m12_nx": Family(("m12-nx.yaml",)),
    "di_m12_plus": Family(("m12-plus.yaml",)),
    "di_m12_xc": Family(("m12-xc.yaml",)),
    "di_d18_sw": Family(("d18-sw.yaml",)),
    "di_r18": Family(("r18.yaml",)),
    "di_mr18": Family(("mr18.yaml",)),
    "di_m12_se2": Family(("m12.yaml",), ("log.scalar_every=2",)),
    # ヘッドの最後の層の凍結が効く長さ（20 回の更新の 0.1 で 2 回: 1 回目と 2 回目は凍結し，3 回目は凍結しない）
    "di_d12_freeze": Family(("d12.yaml",), ("optim.freeze_last_layer=0.1",)),
    # I-JEPA，C-JEPA の VICReg
    "ij_d12": Family(("ij-d12.yaml",)),
    "ij_m12": Family(("ij-m12.yaml",)),
    "ij_m12_nwx": Family(("ij-m12-nwx.yaml",)),
    # 活性化の再計算（逆伝播の中の forward が MoE の振り分けを記録し直す．負荷と偏りは backward の前の記録で数える）
    "ij_m12_ckpt": Family(("ij-m12.yaml",), ("optim.grad_checkpointing=true",)),
    # 勾配の蓄積（回ごとの乱数の種と，回数で割った勾配の和）
    "ij_d12_accum2": Family(("ij-d12.yaml",), ("optim.accum_steps=2",)),
    "ij_d12_vicreg": Family(("ij-d12.yaml",),
                            ("reg.vicreg.ctx_var_weight=0.025", "reg.vicreg.ctx_cov_weight=0.001",
                             "reg.vicreg.ctx_sim_weight=0.025")),
    # 共通の値（公開コードの式と値に合わせた CA．正しさは公開コードとの照合が支える）
    "ca_base": Family((), current=True),
}
DEPENDS = {"anchor": "ca_d"}

# 評価の読み込みの経路
EVAL_PATHS = ("memory", "probe", "load_teacher", "bench", "eva")


# ---------------------------------------------------------------------------- 値の要約


def digest(t: torch.Tensor) -> dict:
    """テンソルのハッシュ（型・形・バイト列）と要約．"""
    t = t.detach().cpu().contiguous()
    h = hashlib.sha256(f"{t.dtype}|{tuple(t.shape)}|".encode())
    raw = t.view(torch.uint8) if t.dtype == torch.bfloat16 else t
    h.update(raw.numpy().tobytes())
    f = t.double()
    nonfinite = int((~torch.isfinite(f)).sum()) if f.numel() else 0
    ff = torch.nan_to_num(f, nan=0.0, posinf=0.0, neginf=0.0)
    return {"sha": h.hexdigest()[:HASH_CHARS], "shape": list(t.shape), "dtype": str(t.dtype).replace("torch.", ""),
            "sum": float(ff.sum()) if ff.numel() else 0.0, "abs_sum": float(ff.abs().sum()) if ff.numel() else 0.0,
            "abs_max": float(ff.abs().max()) if ff.numel() else 0.0, "nonfinite": nonfinite}


def state_digest(state: dict) -> dict:
    return {k: digest(v) for k, v in state.items() if isinstance(v, torch.Tensor)}


# 近さで比べるときの，MoE の振り分けの統計（``moe/`` の記録: 専門家ごとの負荷の変動係数・最大・最小，エントロピーなど）の
# 相対の許容．振り分けは上位 k 個の選択なので，丸めの差で 1 つのトークンの行き先が入れ替わると負荷の値が飛ぶ（ほかの記録の
# ように丸めの大きさでは収まらない）．例えば ca_m12_plus では専門家 1 つあたりの割り当ては平均 51 で，1 つの入れ替わりで
# 負荷の最大・最小は平均の 1/51（約 2 %）動き，変動係数は最大で 1.5 % ほど動く．別の CPU と版では変動係数が 0.25 % ずれた．2e-2 は
# 1 つの入れ替わりをおおむね通す大きさ．振り分けの回帰は，同じ系統の重み・更新の差・評価の出力（ほかの記録とともに 1e-3 の
# まま）が捕まえる．
MOE_SCALAR_RTOL = 2e-2


def close(a: dict, b: dict, rtol: float = 1e-3, atol: float = 1e-4) -> bool:
    """要約が近いか（ハッシュが違うときに，数値の丸めのずれか，違う値かを分ける）．和は絶対値の和に対する比で比べる
    （打ち消し合って 0 に近い和でも，丸めのずれを近いとみなす）．"""
    if a["shape"] != b["shape"] or a["dtype"] != b["dtype"] or a["nonfinite"] != b["nonfinite"]:
        return False
    scale = max(a["abs_sum"], b["abs_sum"])
    return all(abs(a[k] - b[k]) <= rtol * scale + atol for k in ("sum", "abs_sum")) and \
        abs(a["abs_max"] - b["abs_max"]) <= rtol * max(a["abs_max"], b["abs_max"]) + atol


def platform_info() -> dict:
    return {"torch": torch.__version__, "cpu_capability": torch.backends.cpu.get_cpu_capability(),
            "machine": platform.machine(), "threads": THREADS}


# ---------------------------------------------------------------------------- 設定


def _scale_layers(layers, depth0: int) -> list[int]:
    """ブロックの番号の列を深さ ``DEPTH`` に写す（同じ割合の位置．重なりは 1 つにする）．"""
    out: list[int] = []
    for i in layers:
        j = int(i) * DEPTH // depth0
        if j not in out:
            out.append(j)
    return out


def shrink_overrides(cfg: dict) -> list[str]:
    """読んだ設定の大きさを小さくする上書き．構造の分岐（MoE のブロックの並び，Recurrent Depth の 3 段，中ほどの層，
    capi の predictor の規則，Sinkhorn-Knopp の組）は保つ．"""
    from pathssl.backbone import spec_from_dict

    spec = spec_from_dict(cfg["model"])
    m = cfg["ssl"]["method"]
    j = cfg.get(m) or {}
    sac = (cfg.get("reg") or {}).get("sac") or {}
    d0 = spec.depth
    img = GRID * spec.patch
    o = [f"model.width={WIDTH}", f"model.heads={HEADS}", f"model.depth={DEPTH}", f"model.img_size={img}",
         f"augment.global_size={img}", f"augment.local_size={LOCAL_GRID * spec.patch}",
         f"optim.batch_size={BATCH}", f"optim.total_samples={BATCH * 20}"]
    if spec.moe_blocks:
        blocks = [i for i in range(DEPTH) if i * d0 // DEPTH in set(spec.moe_blocks)]
        o += [f"model.moe_blocks={blocks}", f"model.moe.expert_hidden={WIDTH}", f"model.moe.shared_hidden={WIDTH}"]
    if spec.recurrent is not None:
        o += ["model.recurrent.prelude=1", "model.recurrent.core=2", "model.recurrent.coda=1"]
    if m == "dino":
        o += ["ssl.out_dim=64", "ssl.head_hidden=64", "ssl.head_bottleneck=32"]
        return o
    if m == "ca":  # predictor は CAPI の規則（幅とヘッドは encoder と同じ，深さは半分）
        # プロトタイプの数は Sinkhorn-Knopp の 1 組のトークンの数（枚数 × 1 組の位置の数）以下
        groups = GRID ** 2 if j.get("sk_groups") is None else int(j["sk_groups"])
        o += [f"ca.pred_dim={WIDTH}", f"ca.pred_depth={DEPTH // 2}", f"ca.pred_heads={HEADS}",
              f"ca.n_clusters={min(32, BATCH * GRID ** 2 // groups)}"]
    else:
        o += [f"{m}.pred_dim={WIDTH // 2}", f"{m}.pred_depth=2", f"{m}.pred_heads={HEADS}", f"{m}.cls_hidden=64"]
    if m == "ijepa":
        o.append(f"ijepa.layers={_scale_layers(j['layers'], d0)}")
    if float(sac.get("weight") or 0.0):
        o.append("reg.sac.dim=16")
        if sac.get("layers"):
            o.append(f"reg.sac.layers={_scale_layers(sac['layers'], d0)}")
    return o


CURRENT_BASE = GOLDEN_DIR.parents[1] / "configs" / "train" / "base.yaml"
CPU_OVERRIDES_CURRENT = CPU_OVERRIDES


def shrink_overrides_current(cfg: dict) -> list[str]:
    """共通の値の設定を小さくする上書き（大きさ，バッチ，手法の節の predictor とプロトタイプの数）．"""
    from pathssl.backbone import spec_from_dict

    spec = spec_from_dict(cfg["model"])
    m = cfg["ssl"]["method"]
    img = GRID * spec.patch
    o = [f"model.width={WIDTH}", f"model.heads={HEADS}", f"model.depth={DEPTH}", f"model.img_size={img}",
         f"augment.global_size={img}", f"augment.local_size={LOCAL_GRID * spec.patch}",
         f"optim.batch_size={BATCH}", f"optim.total_samples={BATCH * 20}"]
    if m != "ca":
        raise NotImplementedError(f"共通の値の系統は CAPI 型だけ: {m}")
    groups = GRID ** 2 if cfg[m].get("sk_groups") is None else int(cfg[m]["sk_groups"])
    o += [f"{m}.pred_dim={WIDTH}", f"{m}.pred_depth={DEPTH // 2}", f"{m}.pred_heads={HEADS}",
          f"{m}.n_clusters={min(32, BATCH * GRID ** 2 // groups)}", f"{m}.compile_clustering=false",
          f"{m}.cluster_dtype=float32"]
    return o


def family_config(name: str, dep_teacher: Path | None = None) -> tuple[dict, list[str]]:
    """系統の設定と，記録に残す上書きの列（一時的なパスは ``<dep>`` に置き換える）．"""
    fam = FAMILIES[name]
    if fam.current:
        from pathssl.train.config import load_train_config

        files = [CURRENT_BASE, *[CURRENT_BASE.parent / f for f in fam.files]]
        cfg0 = load_train_config(files, overrides=fam.extra)
        over = shrink_overrides_current(cfg0) + list(CPU_OVERRIDES_CURRENT) + list(fam.extra)
        return load_train_config(files, overrides=over), list(over)
    cfg0 = load_cfg(*fam.files, overrides=fam.extra)
    cpu = list(CPU_OVERRIDES) + (list(CPU_OVERRIDES_CA) if cfg0["ssl"]["method"] == "ca" else [])
    over = shrink_overrides(cfg0) + cpu + list(fam.extra)
    shown = list(over)
    if fam.needs == "anchor":
        over.append(f"reg.gram.anchor={dep_teacher}")
        shown.append("reg.gram.anchor=<dep>")
    return load_cfg(*fam.files, overrides=over), shown


# ---------------------------------------------------------------------------- 実行


@contextlib.contextmanager
def cpu_session() -> Iterator[None]:
    """スレッドの数をそろえ，CPU で呼べない記録（GPU のメモリ）を 0 にする．"""
    threads = torch.get_num_threads()
    mem = torch.cuda.max_memory_allocated
    torch.set_num_threads(THREADS)
    torch.cuda.max_memory_allocated = lambda *a, **k: 0
    try:
        yield
    finally:
        torch.set_num_threads(threads)
        torch.cuda.max_memory_allocated = mem


def _states(tr) -> dict[str, dict[str, torch.Tensor]]:
    """記録する重みの写し（節 → キー → テンソル）．"""
    out = {"student": tr.student.state_dict(), "teacher": tr.teacher.state_dict()}
    cl = getattr(algo_of(tr), "clustering", None)
    if cl is not None:
        out["clustering"] = cl.state_dict()
    extra = {}
    for k in ("dino_center", "ibot_center"):
        c = getattr(algo_of(tr), k, None)
        if c is not None:
            extra[k] = c.center
    if extra:
        out["extra"] = extra
    return {sec: {k: v.detach().cpu().clone() for k, v in d.items() if isinstance(v, torch.Tensor)}
            for sec, d in out.items()}


def _weights(states: dict) -> dict:
    return {sec: {k: digest(v) for k, v in d.items()} for sec, d in states.items()}


def _deltas(init: dict, final: dict) -> dict:
    """更新の差（後 − 初期．浮動小数のテンソルだけ）．"""
    out = {}
    for sec, d in final.items():
        out[sec] = {k: digest(v - init[sec][k]) for k, v in d.items()
                    if v.is_floating_point() and k in init.get(sec, {}) and init[sec][k].shape == v.shape}
    return out


def _optimizer(tr) -> dict:
    """AdamW の状態と，パラメータの名前ごとの実際の lr・weight decay・群の決め方（mode，倍率）．"""
    names = {id(p): n for n, p in tr.student.named_parameters()}
    cl = getattr(algo_of(tr), "clustering", None)
    if cl is not None:
        names.update({id(p): f"clustering.{n}" for n, p in cl.named_parameters()})
    out = {}
    for gi, (g, mode, lrs, wds) in enumerate(zip(tr.opt.param_groups, tr.wd_modes, tr.lr_scales, tr.wd_scales)):
        for p in g["params"]:
            st = tr.opt.state.get(p, {})
            row = {"group": gi, "lr": float(g["lr"]), "weight_decay": float(g["weight_decay"]), "mode": str(mode),
                   "lr_scale": float(lrs), "wd_scale": float(wds), "betas": [float(b) for b in g["betas"]],
                   "eps": float(g["eps"])}
            if st:
                row["step"] = float(st["step"])
                row["exp_avg"] = digest(st["exp_avg"])
                row["exp_avg_sq"] = digest(st["exp_avg_sq"])
            out[names.get(id(p), f"<group {gi}>")] = row
    return out


def eval_input(size: int, n: int = 4, seed: int = 1234) -> torch.Tensor:
    """評価の経路に入れる合成の入力（ImageNet の平均と標準偏差で標準化した (n, 3, size, size)）．"""
    from pathssl.train.augment import MEAN, STD

    g = torch.Generator().manual_seed(seed)
    x = torch.randint(0, 256, (n, 3, size, size), generator=g, dtype=torch.uint8).float().div(255)
    return (x - torch.tensor(MEAN).view(1, 3, 1, 1)) / torch.tensor(STD).view(1, 3, 1, 1)


def _features(out: dict) -> dict[str, torch.Tensor]:
    """出力の全体（``full/<キー>``．patch，reg，prefix，coords など）と，評価に使う要約（cls，パッチの平均，CLS のトークン）．"""
    f = {"cls": out["cls"].float()}
    if "patch" in out:
        f["patch_mean"] = out["patch"].float().mean(1)
    if "cls_token" in out:
        f["cls_token"] = out["cls_token"].float()
    for k, v in out.items():
        if isinstance(v, torch.Tensor):
            f[f"full/{k}"] = v
    return f


@torch.no_grad()
def eval_paths(tr, ckpt: Path, x: torch.Tensor) -> dict[str, dict[str, torch.Tensor]]:
    """3 回の後の teacher を，評価の読み込みの経路ごとに読んで ``x`` を通した出力．"""
    got: dict[str, dict[str, torch.Tensor]] = {}
    bb = tr.teacher.backbone
    was = bb.training
    bb.eval()
    try:
        torch.manual_seed(0)
        got["memory"] = _features(bb(x))  # 学習器の teacher（学習の readout のまま）
        with tr._probe_backbone() as pb:  # 学習中の評価
            torch.manual_seed(0)
            got["probe"] = _features(pb(x))
    finally:
        bb.train(was)
    got.update(file_paths(ckpt, x))
    return got


@torch.no_grad()
def file_paths(ckpt: Path, x: torch.Tensor) -> dict[str, dict[str, torch.Tensor]]:
    """保存した teacher のファイルを評価の読み込みの経路（load_teacher，bench，eva）で読んで ``x`` を通した出力．"""
    from pathssl.bench import eva
    from pathssl.bench.encoders import Encoder, Tag, build_backbone
    from pathssl.eval.features import load_teacher

    cpu = torch.device("cpu")
    got: dict[str, dict[str, torch.Tensor]] = {}
    vit, _ = load_teacher(ckpt, cpu)
    torch.manual_seed(0)
    got["load_teacher"] = _features(vit(x))
    small = x[..., : x.shape[-2] - 2 * vit.spec.patch, : x.shape[-1] - 2 * vit.spec.patch]
    torch.manual_seed(0)
    got["load_teacher_small"] = _features(vit(small))
    if vit.spec.readout == "pred":  # capi: 束ねない平均の readout でも読む
        mv, _ = load_teacher(ckpt, cpu, model={"readout": "mean"})
        torch.manual_seed(0)
        got["load_teacher_mean"] = _features(mv(x))
    module, kind = build_backbone({"name": "golden", "ckpt": str(ckpt)}, cpu)
    enc = Encoder("golden", module, kind)
    torch.manual_seed(0)
    got["bench"] = _features(enc(x, Tag("golden"), 0))
    ev = eva.build(ckpt=str(ckpt))
    torch.manual_seed(0)
    got["eva"] = {"cls": ev(x).float()}
    return got


def agreement(feats: dict[str, dict[str, torch.Tensor]]) -> dict:
    """同じ入力の経路どうしの一致（特徴ごとに，ビット単位で同じか，最大の差）．"""
    out = {}
    names = [p for p in EVAL_PATHS if p in feats]
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            row = {}
            for k in ("cls", "patch_mean", "full/patch", "full/prefix"):
                if k in feats[a] and k in feats[b] and feats[a][k].shape == feats[b][k].shape:
                    d = (feats[a][k] - feats[b][k]).abs().max()
                    row[k] = {"equal": bool(torch.equal(feats[a][k], feats[b][k])), "max_abs_diff": float(d)}
            out[f"{a}|{b}"] = row
    return out


def run_family(name: str, work: Path, deps: dict[str, Path] | None = None) -> tuple[dict, Path]:
    """系統を回して記録を返す．2 つ目の値は 3 回の後に保存した teacher のファイル（ほかの系統の錨や目標に使う）．"""
    fam = FAMILIES[name]
    dep = None if fam.needs is None else (deps or {})[DEPENDS[fam.needs]]
    with cpu_session():
        cfg, shown = family_config(name, dep)
        work.mkdir(parents=True, exist_ok=True)
        tr = make_trainer(cfg, work, "cpu", run_dir=Path(tempfile.mkdtemp(dir=work)))
        init = _states(tr)
        rec = {"format": FORMAT, "family": name, "files": list(fam.files), "overrides": shown,
               "method": cfg["ssl"]["method"], "trainer": type(tr).__name__, "accum_steps": tr.accum,
               "local_batch": tr.local_batch, "scalar_every": tr.scalar_every, "init": _weights(init), "steps": []}
        rec["method_name"] = method_name_of(tr)
        for s in range(N_STEPS):
            scalars, tables = capture_records(tr)
            batches = [synthetic(tr, tr.local_batch, seed=100 * s + i) for i in range(tr.accum)]
            tr.train_step(batches)
            rec["steps"].append({
                "scalars": {k: digest(torch.cat([x.reshape(-1) for x in v])) for k, v in sorted(scalars.items())
                            if not k.startswith("speed/")},
                "tables": {k: digest(torch.stack(v)) for k, v in sorted(tables.items())}})
        final = _states(tr)
        rec["final"] = _weights(final)
        rec["delta"] = _deltas(init, final)
        rec["optimizer"] = _optimizer(tr)
        tr.save("teacher")
        ckpt = max((tr.run_dir / "ckpt").glob("teacher_*.pt"))
        x = eval_input(tr.spec.img_size)
        feats = eval_paths(tr, ckpt, x)
        rec["outputs"] = {p: {k: digest(v) for k, v in f.items()} for p, f in feats.items()}
        rec["agreement"] = agreement(feats)
        rec["readout"] = {"train": tr.spec.readout, "load_teacher": _readout_of_ckpt(ckpt)}
    return rec, ckpt


def _readout_of_ckpt(ckpt: Path) -> str:
    from pathssl.eval.features import load_teacher

    return load_teacher(ckpt, torch.device("cpu"))[0].spec.readout


def order(names) -> list[str]:
    """依存（錨と目標の teacher）を先にした順．"""
    names = list(names)
    first = [DEPENDS[FAMILIES[n].needs] for n in names if FAMILIES[n].needs]
    out = []
    for n in first + names:
        if n not in out:
            out.append(n)
    return out


def golden_path(name: str) -> Path:
    return GOLDEN_DIR / f"{name}.json"


LEAF = ("sha", "shape", "dtype", "sum", "abs_sum", "abs_max", "nonfinite")


def _pack(x):
    """値の要約を [sha, 形, 型, 和, 絶対値の和, 絶対値の最大, 有限でない数] の列にする（ファイルを小さくする）．"""
    if isinstance(x, dict):
        if "sha" in x and set(x) == set(LEAF):
            return [x[k] for k in LEAF]
        return {k: _pack(v) for k, v in x.items()}
    if isinstance(x, list):
        return [_pack(v) for v in x]
    return x


def _unpack(x):
    if isinstance(x, dict):
        return {k: _unpack(v) for k, v in x.items()}
    if isinstance(x, list):
        if len(x) == len(LEAF) and isinstance(x[0], str) and isinstance(x[1], list) and len(x[0]) == HASH_CHARS:
            return dict(zip(LEAF, x))
        return [_unpack(v) for v in x]
    return x


def _dump(x, indent: int = 0) -> str:
    """JSON（値の要約 1 つを 1 行にする）．"""
    if isinstance(x, dict) and x and any(isinstance(v, (dict, list)) and (_is_leaf(v) or any(
            isinstance(u, (dict, list)) for u in (v.values() if isinstance(v, dict) else v))) for v in x.values()):
        pad = " " * (indent + 1)
        body = ",\n".join(f"{pad}{json.dumps(k, ensure_ascii=False)}: {_dump(v, indent + 1)}" for k, v in x.items())
        return "{\n" + body + "\n" + " " * indent + "}"
    if isinstance(x, list) and not _is_leaf(x) and any(isinstance(v, (dict, list)) for v in x):
        pad = " " * (indent + 1)
        return "[\n" + ",\n".join(pad + _dump(v, indent + 1) for v in x) + "\n" + " " * indent + "]"
    return json.dumps(x, ensure_ascii=False)


def _is_leaf(v) -> bool:
    return isinstance(v, list) and len(v) == len(LEAF) and isinstance(v[0], str) and isinstance(v[1], list)


def write(rec: dict, path: Path) -> None:
    rec = {**rec, "platform": platform_info()}
    path.write_text(_dump(_pack(rec)) + "\n", encoding="utf-8")


def read(path: Path) -> dict:
    return _unpack(json.loads(path.read_text(encoding="utf-8")))


# ---------------------------------------------------------------------------- 比べる


EXACT_SCALARS = ("sched/",)  # Python で計算する値（環境によらずビット単位で同じはず）
MOE_SCALARS = ("moe/",)  # 近さで比べるとき ``MOE_SCALAR_RTOL`` で比べる記録


def compare(want: dict, got: dict, tolerant: bool) -> tuple[list[str], list[str]]:
    """(違う所，近いが違う所) の一覧．

    ``tolerant`` が偽なら，ハッシュの違いはすべて違う所（近いものには「（近い）」を付ける）．真なら（基準と環境が違い，
    明示して近さで比べるとき），初期の重み・記録・AdamW の状態・評価の出力は要約が近ければ通し，3 回の後の重みは
    更新の差（後 − 初期）の要約で比べる．``sched/`` の記録と，群の lr・weight decay・倍率は常にビット単位で比べる．
    ``moe/`` の記録は，近さで比べるとき相対の許容を ``MOE_SCALAR_RTOL`` に広げる．
    """
    diff: list[str] = []
    near: list[str] = []

    def leaf(where: str, a: dict | None, b: dict | None, exact: bool = False, loose: bool = False) -> None:
        if a is None or b is None:
            diff.append(f"{where}: {'基準にない' if a is None else '今の値にない'}")
        elif a["sha"] != b["sha"]:
            msg = f"{where}: sum {a['sum']!r} → {b['sum']!r}，abs_max {a['abs_max']!r} → {b['abs_max']!r}"
            if (close(a, b, rtol=MOE_SCALAR_RTOL) if loose else close(a, b)) and not exact:
                near.append(msg + "（近い）")
            else:
                diff.append(msg)

    def table(where: str, a: dict, b: dict, rename=None, exact=lambda k: False, loose=lambda k: False) -> None:
        rename = rename or (lambda k: k)
        b2 = dict(b)
        for k, v in a.items():
            leaf(f"{where}/{k}", v, b2.pop(rename(k), None), exact(k), loose(k))
        for k in b2:
            diff.append(f"{where}/{k}: 基準にない")

    if want.get("trainer") != got.get("trainer"):
        diff.append(f"trainer: {want.get('trainer')!r} → {got.get('trainer')!r}")
    for key in ("method", "accum_steps", "local_batch", "scalar_every", "readout"):
        if want.get(key) != got.get(key):
            diff.append(f"{key}: {want.get(key)!r} → {got.get(key)!r}")
    stages = ("init", "delta") if tolerant else ("init", "final", "delta")
    for stage in stages:
        for sec in sorted(set(want[stage]) | set(got[stage])):
            table(f"{stage}/{sec}", want[stage].get(sec, {}), got[stage].get(sec, {}))
    if len(want["steps"]) != len(got["steps"]):
        diff.append(f"steps: {len(want['steps'])} → {len(got['steps'])}")
    for i, (a, b) in enumerate(zip(want["steps"], got["steps"])):
        table(f"step{i}/scalars", a["scalars"], b["scalars"], exact=lambda k: k.startswith(EXACT_SCALARS),
              loose=lambda k: tolerant and k.startswith(MOE_SCALARS))
        table(f"step{i}/tables", a["tables"], b["tables"])
    wo, go = want["optimizer"], dict(got["optimizer"])
    for name, a in wo.items():
        b = go.pop(name, None)
        if b is None:
            diff.append(f"optimizer/{name}: 今の値にない")
            continue
        for k in ("lr", "weight_decay", "mode", "lr_scale", "wd_scale", "betas", "eps", "step"):
            if a.get(k) != b.get(k):
                diff.append(f"optimizer/{name}/{k}: {a.get(k)!r} → {b.get(k)!r}")
        for k in ("exp_avg", "exp_avg_sq"):
            if k in a or k in b:
                leaf(f"optimizer/{name}/{k}", a.get(k), b.get(k))
    for name in go:
        diff.append(f"optimizer/{name}: 基準にない")
    for p in sorted(set(want["outputs"]) | set(got["outputs"])):
        table(f"outputs/{p}", want["outputs"].get(p, {}), got["outputs"].get(p, {}))
    for pair, row in want["agreement"].items():
        g = got["agreement"].get(pair, {})
        for k, v in row.items():
            if v["equal"] != g.get(k, {}).get("equal"):
                diff.append(f"agreement/{pair}/{k}: equal {v['equal']} → {g.get(k, {}).get('equal')}")
    if tolerant:
        return diff, near
    return diff + near, near
