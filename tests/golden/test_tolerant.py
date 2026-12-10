"""近さで比べる経路（``PATHSSL_GOLDEN_TOLERANT=1``）の試験．

回帰の基準の JSON の値を，別の CPU と PyTorch・NumPy・scikit-learn の版で実際に出た差だけずらすと通り，意味のある大きさの
違い（値が数 % 変わる，整数・構造・型・形が変わる）は落ちることを確かめる．環境変数がなければ（または
``PATHSSL_GOLDEN_STRICT=1`` なら），同じ差でもビット単位で比べて落ちることも確かめる．
"""

from __future__ import annotations

import copy
import json
import shutil

import pytest

from tests.support import eval_golden as EG
from tests.support import golden as G

# 別の環境で評価の基準と違った値（基準の名前 → [(キーの列, 出た値)]）
CI_DIFFS = {
    "patch_commands": [
        (("out", "segpath/tiny/tiles/ab_Type.json", "val_dice", "100.0", "float"), "0x1.a7869c17d7af8p-1"),
        (("out", "nucleus_types/tiny/nuclei.csv", "text"), "f71f1c367316e9c06fe1b697"),
    ],
    "patch_segpath": [
        (("evaluate", "val_dice", "1.0", "float"), "0x1.cb4640ed26e4cp-1"),
        (("evaluate", "tiles", "sha"), "a31137785632b68d2b7beab6"),
    ],
    "eval_report": [
        (("report.json", 0, "value", "float"), "0x1.001ae80000000p+0"),
        (("report.json", 2, "value", "float"), "0x1.001dc40000000p+0"),
        (("report.json", 6, "value", "float"), "0x1.000ec00000000p+0"),
        (("report.csv", "text"), "76357e1f126871180f5dca5c"),
    ],
    "bench_pipeline": [
        (("results/count/tiny/log.json", "runs", "fold1_seed0", "history", 0, "val_main", "float"),
         "0x1.1cd98811745d2p+1"),
        (("results/count/tiny/log.json", "runs", "fold1_seed0", "history", 1, "train_l1", "float"),
         "0x1.69b22eaaaaaabp+2"),
        (("results/cls/tiny/log.json", "runs", "fold2_seed0", "history", 0, "train_loss", "float"),
         "0x1.6da8d35555555p-1"),
        (("results/cls/tiny/fold1_seed0.parquet", "sha"), "0d0771c6f62ccf92fcd24899"),
    ],
    "encoders": [
        (("uni2h", "cls", "sha"), "b073b1df1db8ff4531dd0081"),
        (("kaiko_vits16", "patch", "sha"), "eb5e963b394ac7b30807a350"),
    ],
    "patch_nucleus_head": [
        (("run", "curves", "sha"), "eb00cc069a97e00ba2e3c3db"),
        (("tokens", "feats.npy", "bytes"), "b96a1bcf5754c3238d2a6d6b"),
    ],
}


def _load(name: str) -> dict:
    return json.loads((EG.EVAL_DIR / f"{name}.json").read_text(encoding="utf-8"))


def _get(d, keys):
    for k in keys:
        d = d[k]
    return d


def _set(d, keys, value) -> None:
    _get(d, keys[:-1])[keys[-1]] = value


def _scale(d, keys, factor: float) -> None:
    _set(d, keys, float.fromhex(_get(d, keys)) * factor)
    _set(d, keys, _get(d, keys).hex())


@pytest.fixture
def eval_dir(tmp_path, monkeypatch):
    """基準を写した置き場（``check`` が読む場所をここにする）．"""
    for name in CI_DIFFS:
        shutil.copy(EG.EVAL_DIR / f"{name}.json", tmp_path / f"{name}.json")
    monkeypatch.setattr(EG, "EVAL_DIR", tmp_path)
    monkeypatch.delenv(EG.WRITE_ENV, raising=False)
    monkeypatch.delenv(EG.STRICT_ENV, raising=False)
    monkeypatch.setenv(EG.TOLERANT_ENV, "1")
    return tmp_path


def _with_ci_diffs(name: str) -> dict:
    got = _load(name)
    for keys, value in CI_DIFFS[name]:
        assert _get(got, keys) != value
        _set(got, keys, value)
    return got


@pytest.mark.parametrize("name", list(CI_DIFFS))
def test_eval_tolerant_passes_ci_diffs(eval_dir, name):
    EG.check(name, _with_ci_diffs(name))


@pytest.mark.parametrize("name", list(CI_DIFFS))
def test_eval_without_tolerant_is_bitwise(eval_dir, monkeypatch, name):
    got = _with_ci_diffs(name)
    monkeypatch.delenv(EG.TOLERANT_ENV)
    with pytest.raises(AssertionError, match="ビット単位"):
        EG.check(name, got)
    monkeypatch.setenv(EG.TOLERANT_ENV, "1")
    monkeypatch.setenv(EG.STRICT_ENV, "1")
    with pytest.raises(AssertionError, match="ビット単位"):
        EG.check(name, got)


def _drop(d, keys) -> None:
    del _get(d, keys[:-1])[keys[-1]]


BENCH_LOG = ("results/count/tiny/log.json", "runs", "fold1_seed0", "history", 0, "val_main", "float")
WEAK_C = ("out", "segpath/tiny/tiles/ab_Type.json", "val_dice", "100.0", "float")

# 近さで比べても落ちる違い（基準の名前，説明，got を変える関数）
REGRESSIONS = [
    ("bench_pipeline", "損失の推移が 1 % 変わる", lambda d: _scale(d, BENCH_LOG, 1.01)),
    ("eval_report", "報告の値が 0.2 % 変わる", lambda d: _scale(d, ("report.json", 0, "value", "float"), 1.002)),
    ("patch_segpath", "選んだ C の検証の Dice が 1.5 % 変わる",
     lambda d: _scale(d, ("evaluate", "val_dice", "1.0", "float"), 1.015)),
    ("patch_commands", "正則化の弱い C の Dice が 8 % 変わる", lambda d: _scale(d, WEAK_C, 0.92)),
    ("patch_commands", "選んだ C が変わる",
     lambda d: _set(d, ("out", "segpath/tiny/tiles/ab_Type.json", "C", "float"), (1.0).hex())),
    ("patch_commands", "NaN になる", lambda d: _set(d, WEAK_C, float("nan").hex())),
    ("patch_segpath", "整数が変わる", lambda d: _set(d, ("evaluate", "n_train_tiles"), 17)),
    ("patch_segpath", "表の行の数が変わる", lambda d: _set(d, ("evaluate", "tiles", "rows"), 17)),
    ("patch_segpath", "表の列が変わる", lambda d: _get(d, ("evaluate", "tiles", "frame")).pop()),
    ("encoders", "テンソルの形が変わる", lambda d: _set(d, ("uni2h", "cls", "shape"), [2, 384])),
    ("encoders", "テンソルの型が変わる", lambda d: _set(d, ("uni2h", "cls", "tensor"), "torch.float16")),
    ("patch_commands", "文字列が変わる",
     lambda d: _set(d, ("out", "segpath/tiny/tiles/ab_Type.json", "task"), "other")),
    ("bench_pipeline", "ファイルがなくなる", lambda d: _drop(d, ("results/cls/tiny/fold1_seed0.parquet",))),
    ("bench_pipeline", "ファイルが増える", lambda d: _set(d, ("results/extra.csv",), {"text": "0" * 24})),
    ("bench_pipeline", "tar の中のファイルがなくなる", lambda d: _drop(d, ("regions40/case00.tar", "case00_0000.png"))),
    ("eval_report", "リストの長さが変わる", lambda d: _get(d, ("report.json",)).pop()),
    ("patch_nucleus_head", "ハッシュがほかの型の値になる", lambda d: _set(d, ("run", "curves", "sha"), 0)),
]


@pytest.mark.parametrize("name,what,change", REGRESSIONS, ids=[r[1] for r in REGRESSIONS])
def test_eval_tolerant_catches_regressions(eval_dir, name, what, change):
    got = _with_ci_diffs(name)
    change(got)
    with pytest.raises(AssertionError, match="近さで比べて"):
        EG.check(name, got)


def test_eval_tolerant_skips_hashes_in_tar(eval_dir):
    got = _load("bench_pipeline")
    _set(got, ("regions40/case00.tar", "case00_0000.png"), "f" * 24)
    EG.check("bench_pipeline", got)


def test_eval_weak_c_tolerance_is_only_for_c_above_one(eval_dir):
    """同じ 3 % の差でも，C = 100 は通り，C = 0.01（選ばれた C）は落ちる．"""
    got = _load("patch_commands")
    _scale(got, WEAK_C, 0.97)
    EG.check("patch_commands", got)
    _scale(got, ("out", "segpath/tiny/tiles/ab_Type.json", "val_dice", "0.01", "float"), 0.97)
    with pytest.raises(AssertionError, match="0.01"):
        EG.check("patch_commands", got)


# ---------------------------------------------------------------------------- 学習の基準


def _scalar(rec: dict, step: int, key: str, value: float) -> None:
    s = rec["steps"][step]["scalars"][key]
    assert s["shape"] == [1]
    s.update(sha="0" * G.HASH_CHARS, sum=value, abs_sum=abs(value), abs_max=abs(value))


@pytest.fixture(scope="module")
def ca_m12_plus() -> dict:
    return G.read(G.golden_path("ca_m12_plus"))


def test_train_moe_scalars_pass_ci_diff(ca_m12_plus):
    """別の環境で出た MoE の負荷の変動係数の差（相対 0.25 %）は，近さで比べると通り，ビット単位では落ちる．"""
    got = copy.deepcopy(ca_m12_plus)
    assert G.compare(ca_m12_plus, got, tolerant=True) == ([], [])
    _scalar(got, 2, "moe/load_cv/b01", 0.34693509340286255)
    diff, near = G.compare(ca_m12_plus, got, tolerant=True)
    assert not diff and len(near) == 1
    diff, _ = G.compare(ca_m12_plus, got, tolerant=False)
    assert len(diff) == 1


@pytest.mark.parametrize("key,factor", [("moe/load_cv/b01", 1.05), ("moe/router_entropy/b03", 0.95),
                                        ("collapse/h_sqnorm", 1.0025)])
def test_train_tolerant_catches_larger_diffs(ca_m12_plus, key, factor):
    """MoE の記録でも 5 % の差は落ちる．ほかの記録の許容は広げていない（0.25 % の差で落ちる）．"""
    got = copy.deepcopy(ca_m12_plus)
    _scalar(got, 2, key, ca_m12_plus["steps"][2]["scalars"][key]["sum"] * factor)
    diff, _ = G.compare(ca_m12_plus, got, tolerant=True)
    assert len(diff) == 1 and key in diff[0]
