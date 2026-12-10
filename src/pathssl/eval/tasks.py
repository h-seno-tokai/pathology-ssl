"""評価の課題の登録の表: 課題の名前 → データ（場所は設定の paths のキー），前処理，読み出し，ヘッド，指標，軽い評価（学習中）と
本番の評価の値．

軽い評価と本番の評価は同じ課題の定義と前処理を使い，違うのは件数と反復の数だけにする．学習中の評価（``pathssl.eval.callback``）は
軽い評価の値を既定値として読む（設定の ``probe_extra`` が上書きする）．本番の評価の値は ``configs/patch/base.yaml`` などの設定に
あり，この表は同じ値を持つ（試験で突き合わせる）．今の前処理の違いで直すものは ``note`` に書く．

- ``tcga_knn``: 固定したタイル（TCGA のホールドアウトと事前学習の一部，倍率 4 つ）の k 近傍とランク．
- ``case_label``: 症例のラベル（例: 悪性リンパ腫の病型）．軽い評価は症例の単位の k 近傍，本番は ABMIL（``pathssl-bench cls``）．
- ``region_count``: 領域の細胞の数の回帰（``pathssl-bench count``．本番だけ）．
- ``nuclei_types``: 細胞核の種類（パッチトークンを核の画素で読む線形のヘッド）．
- ``segpath``: SegPath の 1 つの課題（画素ごとの 2 値の線形のヘッド．Dice）．
- eva の課題（``crc``，``patch_camelyon``，``camelyon16_small``，``panda_small``．``pathssl.bench.eva``．本番だけ）:
  CRC は eva の設定のまま，検証と試験に同じ組（公表の試験の組）を使う．公表されている値と比べるための意図した設計で，
  選んだ値は試験の組の上の最良の値になる．
- 読み出し: スライド・症例・タイルの単位の課題は CLS（Virchow2 も CLS だけ．本研究の CA は readout pred），局所の課題
  （細胞核の種類，SegPath，領域の数）はパッチトークン．
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class Task:
    name: str
    data: str  # 設定の paths のキー（軽い評価の / 本番の評価の）
    preprocess: dict[str, Any]
    readout: tuple[str, ...]  # cls（画像全体の特徴），mean（パッチトークンの平均），patch（パッチトークン）
    head: str
    metrics: tuple[str, ...]
    light: dict[str, Any] | None = None  # 学習中の軽い評価の値（件数，反復）
    full: dict[str, Any] | None = None  # 本番の評価の値
    scalars: tuple[str, ...] = ()  # 学習中の評価の記録の名前の先頭
    note: str = ""
    extra: dict[str, Any] = field(default_factory=dict)


TASKS: dict[str, Task] = {}


def register_task(t: Task) -> Task:
    if t.name in TASKS:
        raise ValueError(f"課題 {t.name!r} はもう登録してある")
    TASKS[t.name] = t
    return t


register_task(Task(
    name="tcga_knn", data="probe / data_root（holdout）",
    preprocess={"mags": ("40x", "20x", "10x", "5x"), "crop": 224, "normalize": "imagenet"},
    readout=("cls", "mean"), head="knn",
    metrics=("rankme_centered", "knn_project", "inst_given_project", "project_given_inst"),
    light={"tiles": "probe-set の固定したタイル", "batch": 256},
    full={"command": "pathssl-eval features --set holdout"},
    scalars=("probe/", "probe_mean/", "probe_route/", "probe_iters/", "probe_map/")))

register_task(Task(
    name="case_label", data="probe_labels / labels（bench）",
    preprocess={"mag": "20x", "tile": "最高解像度の 448 を LANCZOS で 224 に（pathssl.bench.images.read_tile）",
                "normalize": "imagenet"},
    readout=("cls", "mean"), head="case_knn（軽い）/ abmil（本番）", metrics=("balanced_accuracy", "accuracy", "auroc"),
    light={"sizes": [224], "case_k": 10, "mag": "20x", "tasks": ["subtype3"]},
    full={"command": "pathssl-bench cls", "mag": "20x"},
    scalars=("probe_label/", "probe_label_mean/"),
    note="軽い評価の集合は pathssl.eval.label_set で本番と同じ前処理で作る．40x（縮めない）は 40x で学習したモデルの評価に選ぶ．"
         "軽い評価で測る課題は本番と同じ 3 クラスの病型（subtype3）だけ（集合にほかの課題があっても測らない）"))

register_task(Task(
    name="region_count", data="labels / regions40（bench）", preprocess={"normalize": "imagenet"},
    readout=("patch",), head="count", metrics=("normalized_mae",), full={"command": "pathssl-bench count"}))

register_task(Task(
    name="nuclei_types", data="probe_nuclei / nuclei_data（patch）",
    preprocess={"size": 224, "normalize": "imagenet", "n_pixels": 64},
    readout=("patch",), head="logreg（核の画素）", metrics=("macro_f1", "accuracy"),
    light={"size": 224, "n_crops": 8, "dihedral": [0, 5], "n_pixels": 64, "c": [3.7e-5, 1.4e-3, 5.2e-2, 1.93],
           "max_iter": 300, "inner": 2},
    full={"size": 224, "n_crops": 32, "dihedral": list(range(8)), "n_pixels": 64, "c_min": 1.0e-6, "c_max": 1.0e+5,
          "n_c": 8, "max_iter": 1000, "inner": 4},
    scalars=("probe_nuclei/",)))

register_task(Task(
    name="segpath", data="probe_segpath / segpath_tiles（patch）",
    preprocess={"size": 224, "normalize": "imagenet", "n_pixels": 64},
    readout=("patch",), head="logreg（画素）", metrics=("dice",),
    light={"name": "segpath_smooth", "c": [1e-3, 5.2e-2, 1.93], "batch": 64, "max_iter": 300},
    full={"c_min": 1.0e-6, "c_max": 1.0e+5, "n_c": 8, "max_iter": 1000},
    scalars=("probe_extra/segpath",)))

for _name, _note in (("crc", "検証と試験に同じ組（CRC-VAL-HE-7K）を使う（公表の値と比べるための意図した設計）"),
                     ("patch_camelyon", ""), ("camelyon16_small", ""), ("panda_small", "")):
    register_task(Task(name=_name, data=f"configs/bench/eva/{_name}.yaml", preprocess={"eva": True}, readout=("cls",),
                       head="eva", metrics=("eva",), full={"command": "eva predict_fit"}, note=_note))

# 下流の評価のまとめの表の task → 課題の名前
BENCH_TASKS = {"cls": "case_label", "count": "region_count"}


def task_of_scalar(name: str) -> str:
    """学習中の評価の記録の名前 → 課題の名前（登録の無い名前は先頭の部分）．"""
    best = ""
    for t in TASKS.values():
        for p in t.scalars:
            if name.startswith(p) and len(p) > len(best):
                best, task = p, t.name
    return task if best else name.split("/")[0]
