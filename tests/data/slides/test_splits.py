import pytest

from pathssl.data.core.hashing import sha256_hex
from pathssl.data.slides import splits

SALT = "moevit-holdout-v1"


def patients(n, prefix="TCGA-AA-"):
    return [f"{prefix}{i:04d}" for i in range(n)]


@pytest.mark.parametrize(
    "n, expected",
    [
        (0, 0),
        (1, 1),  # 最低 10 人だが患者数が上限
        (5, 5),
        (39, 10),  # 3.9 → 4 → 最低 10
        (44, 10),
        (100, 10),
        (104, 10),  # 10.4 → 10
        (105, 11),  # 10.5 → 11（0.5 は切り上げ）
        (25 * 6, 15),
        (1000, 100),
        (1133, 113),  # 113.3 → 113
        (1137, 114),  # 113.7 → 114
    ],
)
def test_holdout_count(n, expected):
    assert splits.holdout_count(n, 0.10, 10) == expected


def test_holdout_count_rounds_half_up_without_float_error():
    # 0.1 * 25 や 0.1 * 35 は浮動小数点では 2.5000000000000004 / 3.5 になりうる．分数で数えるので常に切り上げ
    assert splits.holdout_count(25, 0.10, 0) == 3
    assert splits.holdout_count(35, 0.10, 0) == 4
    assert splits.holdout_count(45, 0.10, 0) == 5


def test_holdout_is_deterministic_and_order_free():
    p = patients(200)
    a = splits.holdout_patients(p, 0.10, 10, SALT)
    b = splits.holdout_patients(list(reversed(p)) + p[:5], 0.10, 10, SALT)  # 順序・重複に依らない
    assert a == b and len(a) == 20


def test_holdout_takes_smallest_hashes():
    p = patients(300)
    held = splits.holdout_patients(p, 0.10, 10, SALT)
    ranked = sorted(p, key=lambda x: sha256_hex(SALT, x))
    assert held == ranked[:30]
    rest = set(p) - set(held)
    assert all(sha256_hex(SALT, h) < sha256_hex(SALT, r) for h in held for r in list(rest)[:20])


def test_salt_changes_the_selection():
    p = patients(300)
    assert set(splits.holdout_patients(p, 0.10, 10, SALT)) != set(splits.holdout_patients(p, 0.10, 10, "other"))


def test_assign_splits_is_per_project():
    pairs = [("TCGA-A", f"A-{i}") for i in range(100)] + [("TCGA-B", f"B-{i}") for i in range(39)]
    pairs += [("TCGA-A", "A-3")]  # 同じ患者の 2 枚目のスライド
    out = splits.assign_splits(pairs, fraction=0.10, min_patients=10, salt=SALT)
    assert sum(v == "holdout" for (p, _), v in out.items() if p == "TCGA-A") == 10
    assert sum(v == "holdout" for (p, _), v in out.items() if p == "TCGA-B") == 10
    assert set(out.values()) == {"holdout", "pretrain"}


def test_same_patient_id_in_two_projects_is_counted_separately():
    out = splits.assign_splits([("P1", "x"), ("P2", "x")], fraction=0.10, min_patients=1, salt=SALT)
    assert set(out) == {("P1", "x"), ("P2", "x")}


def test_holdout_independent_of_other_patients_membership_in_other_projects():
    base = [("TCGA-A", f"A-{i}") for i in range(100)]
    a = splits.assign_splits(base, fraction=0.10, min_patients=10, salt=SALT)
    b = splits.assign_splits(base + [("TCGA-B", f"B-{i}") for i in range(50)], fraction=0.10, min_patients=10, salt=SALT)
    assert all(b[k] == v for k, v in a.items())
