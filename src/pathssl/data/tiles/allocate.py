"""倍率ごとの枚数の割り当て（水位法）と，スライド内の候補の選択（キーの小さい順に取る決定的な乱数）．"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from pathssl.data.core.hashing import sha256_hex, sha256_int


# --------------------------------------------------------------------------- 割り当て（水位法）と選択


def water_fill_cap(counts: Sequence[int] | np.ndarray, total: int | None) -> tuple[int | None, int]:
    """合計が ``total`` 以下になる最大の整数の上限 ``c``（``sum(min(n_s, c)) <= total``）と，余り ``total - sum(min(n_s, c))``．

    上限が要らないときは ``(None, 0)``（上限なし）: ``total`` が None（取れる分すべて），対象のスライドがない，または候補の合計が
    ``total`` 以下（全部取っても届かない．届かない分は割り当てられず，``caps.json`` の ``shortfall`` に残る）．
    ``c`` を有限にすると，上限なしのはずのホールドアウトのスライドまで切ってしまうので，このときは ``c`` を決めない．
    そうでなければ ``0 <= 余り < (n_s > c のスライドの数)`` で，二分探索で求める．
    """
    n = np.asarray(counts, dtype=np.int64)
    if total is None or len(n) == 0 or int(n.sum()) <= total:
        return None, 0
    lo, hi = 0, int(n.max())  # f(lo) <= total < f(hi)
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if int(np.minimum(n, mid).sum()) <= total:
            lo = mid
        else:
            hi = mid
    return lo, int(total - np.minimum(n, lo).sum())


def remainder_order(slide_ids: Sequence[str], code: str, salt: str) -> list[int]:
    """余りを配る順序（``sha256(salt|code|slide_id)`` の昇順，同じなら ``slide_id`` の順）．``slide_ids`` の添字を返す．"""
    keys = [(sha256_hex(salt, code, sid), sid) for sid in slide_ids]
    return sorted(range(len(slide_ids)), key=keys.__getitem__)


def allocate(counts: Sequence[int] | np.ndarray, cap: int | None, remainder: int, order: Sequence[int]) -> np.ndarray:
    """スライドごとの枚数．``min(n_s, cap)``．``order``（添字の並び）の先頭から ``n_s > cap`` のスライド ``remainder`` 枚に 1 枚ずつ足す．"""
    n = np.asarray(counts, dtype=np.int64)
    if cap is None:
        return n.copy()
    alloc = np.minimum(n, cap)
    if remainder > 0:
        extra = [i for i in order if n[i] > cap][:remainder]
        alloc[extra] += 1
    return alloc


def selection_keys(salt: str, slide_id: str, code: str, n: int) -> np.ndarray:
    """候補 ``n`` 個のキー（PCG64 の生の 64 bit．種は ``sha256(salt|slide_id|code)``）．numpy の版が変わっても同じ値になる．"""
    if n <= 0:
        return np.zeros(0, dtype=np.uint64)
    bitgen = np.random.PCG64(np.random.SeedSequence(sha256_int(salt, slide_id, code)))
    return bitgen.random_raw(n)


def select_indices(salt: str, slide_id: str, code: str, candidates: np.ndarray, k: int) -> np.ndarray:
    """候補（昇順の番号の配列）から ``k`` 個を一様に非復元で選ぶ（番号の昇順で返す）．キーの小さい順に先頭 ``k`` 個．"""
    n = len(candidates)
    if k >= n:
        return candidates.copy()
    if k <= 0:
        return candidates[:0].copy()
    order = np.argsort(selection_keys(salt, slide_id, code, n), kind="stable")[:k]
    return np.sort(candidates[order])
