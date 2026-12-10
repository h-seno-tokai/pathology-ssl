"""評価の結果の 1 つの形（足すだけの形．今までの出力の名前と列はそのまま出し続ける）．

1 行が 1 つの値: ``model``（モデルの名前やタグ），``checkpoint``（重みのファイルか学習中の時点），``task``（``pathssl.eval.tasks``
の課題の名前．登録の無い値は記録の名前の先頭），``mode``（light は学習中の軽い評価，full は本番の評価），``metric``，``value``，
``ci_low``・``ci_high``（信頼区間．無ければ null），``seed``，``commit``，``extra``（課題ごとの補足）．
ファイルは JSON Lines（1 行 1 つの値）で，書くたびに足す．
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterable

FIELDS = ("model", "checkpoint", "task", "mode", "metric", "value", "ci_low", "ci_high", "seed", "commit", "extra")
MODES = ("light", "full")


@dataclass
class Result:
    model: str
    checkpoint: str
    task: str
    mode: str
    metric: str
    value: float | None
    ci_low: float | None = None
    ci_high: float | None = None
    seed: int | None = None
    commit: str = ""
    extra: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.mode not in MODES:
            raise ValueError(f"mode は {' か '.join(MODES)}: {self.mode!r}")


def _num(v) -> float | None:
    if v is None:
        return None
    v = float(v)
    return None if math.isnan(v) else v


def _plain(o):
    return o.item() if hasattr(o, "item") else str(o)


def write_results(path: Path, rows: Iterable[Result], append: bool = True) -> None:
    """結果を JSON Lines で書く（append なら足し，偽なら書き直す．NaN は null）．"""
    rows = list(rows)
    path = Path(path)
    if not rows and append:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a" if append else "w", encoding="utf-8") as f:
        for r in rows:
            d = asdict(r)
            for k in ("value", "ci_low", "ci_high"):
                d[k] = _num(d[k])
            f.write(json.dumps(d, ensure_ascii=False, default=_plain) + "\n")


def read_results(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def light_rows(values: dict[str, float], *, model: str, checkpoint: str, seed: int | None, commit: str,
               samples: int | None = None) -> list[Result]:
    """学習中の評価の記録（``probe/...`` などの名前 → 値）を結果の形にする．課題は記録の名前の先頭から決める
    （``pathssl.eval.tasks.task_of_scalar``）．計った時間（``.../seconds``）は除く．"""
    from pathssl.eval.tasks import task_of_scalar

    out = []
    for k, v in values.items():
        if k.endswith("/seconds"):
            continue
        out.append(Result(model=model, checkpoint=checkpoint, task=task_of_scalar(k), mode="light", metric=k, value=v,
                          seed=seed, commit=commit, extra={} if samples is None else {"samples": samples}))
    return out


def summary_rows(summary, *, commit: str, mode: str = "full") -> list[Result]:
    """下流の評価のまとめの表（``results/summary.csv``．列 tag，task，metric，value，lo，hi，n）を結果の形にする．"""
    from pathssl.eval.tasks import BENCH_TASKS

    out = []
    for r in summary.itertuples(index=False):
        d = r._asdict()
        out.append(Result(model=str(d["tag"]), checkpoint="", task=BENCH_TASKS.get(str(d["task"]), str(d["task"])),
                          mode=mode, metric=str(d["metric"]), value=d.get("value"), ci_low=d.get("lo"),
                          ci_high=d.get("hi"), commit=commit,
                          extra={k: v for k, v in d.items() if k not in ("tag", "task", "metric", "value", "lo", "hi")
                                 and v == v}))
    return out
