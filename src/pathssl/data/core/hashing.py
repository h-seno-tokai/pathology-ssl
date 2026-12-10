"""ソルト付きの決定的な並べ替えや乱数の種に使う SHA-256 のハッシュ．"""

from __future__ import annotations

import hashlib


def sha256_hex(*parts: str, sep: str = "|") -> str:
    """``sep`` で連結した文字列の SHA-256（16 進）．ソルト付きの決定的な並べ替えや乱数の種に使う．"""
    return hashlib.sha256(sep.join(parts).encode("utf-8")).hexdigest()


def sha256_int(*parts: str, sep: str = "|") -> int:
    return int(sha256_hex(*parts, sep=sep), 16)
