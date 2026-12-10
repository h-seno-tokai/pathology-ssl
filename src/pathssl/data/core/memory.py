"""プロセスのメモリ（解放済みの領域を OS へ返す）．"""

from __future__ import annotations


def release_memory() -> None:
    """解放済みのメモリを OS へ返させる（glibc の malloc_trim）．大きなマスクを読んだ後もワーカーの常駐メモリが膨らまないようにする．

    glibc を読み込めない環境では何もしない．
    """
    try:
        import ctypes

        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except (OSError, AttributeError):
        pass
