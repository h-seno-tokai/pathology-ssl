"""プロジェクトごとの患者単位ホールドアウト．

各プロジェクトで患者の ``fraction`` を事前学習から外す（四捨五入，最低 ``min_patients`` 人）．
選ぶ患者は ``sha256(salt|patient_id)`` の昇順で先頭から ``k`` 人．ソルトと患者 ID だけで決まるので，
スライドの除外状況（マスクの有無など）が変わっても結果は変わらない．
"""

from __future__ import annotations

from collections.abc import Iterable
from fractions import Fraction

from pathssl.data.core.hashing import sha256_hex

HOLDOUT = "holdout"
PRETRAIN = "pretrain"


def holdout_count(n_patients: int, fraction: float, min_patients: int) -> int:
    """ホールドアウトする患者数．``fraction × n`` を四捨五入（0.5 は切り上げ）し，``min_patients`` 以上，``n`` 以下にする．"""
    if n_patients <= 0:
        return 0
    k = int((Fraction(str(fraction)) * n_patients + Fraction(1, 2)).__floor__())
    return min(max(k, int(min_patients)), n_patients)


def holdout_patients(patients: Iterable[str], fraction: float, min_patients: int, salt: str) -> list[str]:
    """ホールドアウトする患者 ID（ハッシュ順）．``patients`` の重複と順序は結果に影響しない．"""
    unique = sorted(set(patients))
    k = holdout_count(len(unique), fraction, min_patients)
    ordered = sorted(unique, key=lambda p: (sha256_hex(salt, p), p))
    return ordered[:k]


def assign_splits(project_patient_pairs: Iterable[tuple[str, str]], *, fraction: float, min_patients: int, salt: str) -> dict[tuple[str, str], str]:
    """``(project, patient_id)`` ごとの分割（``holdout`` / ``pretrain``）．患者はプロジェクトの中で数える．"""
    by_project: dict[str, set[str]] = {}
    for project, patient in project_patient_pairs:
        by_project.setdefault(project, set()).add(patient)
    out: dict[tuple[str, str], str] = {}
    for project, patients in by_project.items():
        held = set(holdout_patients(patients, fraction, min_patients, salt))
        for p in patients:
            out[(project, p)] = HOLDOUT if p in held else PRETRAIN
    return out
