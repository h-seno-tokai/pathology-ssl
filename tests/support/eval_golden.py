"""評価の回帰の基準（``tests/golden/eval/<名前>.json``）: 評価の試験が出した数値・表・ファイルの要約（値のハッシュ）．

基準はコードを変えてから作り直さない．作るときは，基準にするコードの src を ``PYTHONPATH`` に置き，環境変数 ``PATHSSL_EVAL_GOLDEN_WRITE=1`` で評価の試験を回す（``check`` が基準を書く）．ふだんは
``check`` が基準と比べる（基準が無ければ失敗）．値はビット単位で比べる（浮動小数は IEEE の表現のハッシュ）．

ファイルの要約: parquet と csv は表の文字列，json は正規化した文字列，``.pt`` は中身（テンソルは型・形・バイト列），
tar は中のファイルの名前とバイト列．実行の場所の絶対パスは ``<root>`` に置き換え，計った時間の列とキー（``VOLATILE``）は除く．
"""

from __future__ import annotations

import hashlib
import json
import os
import tarfile
from pathlib import Path
from typing import Any

import numpy as np
import torch

EVAL_DIR = Path(__file__).resolve().parents[1] / "golden" / "eval"
WRITE_ENV = "PATHSSL_EVAL_GOLDEN_WRITE"
HASH_CHARS = 24
VOLATILE = ("seconds", "time", "elapsed", "commit")  # 計った時間とコードのコミットの列とキー（要約から除く）


def _volatile(k) -> bool:
    return isinstance(k, str) and (k in VOLATILE or k.startswith("seconds_"))


def _sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()[:HASH_CHARS]


def digest(x: Any, root: str | None = None) -> Any:
    """値の要約（JSON にできる形）．テンソルと配列は型・形・バイト列のハッシュ，表は文字列のハッシュ．"""
    import pandas as pd

    if isinstance(x, torch.Tensor):
        t = x.detach().cpu().contiguous()
        return {"tensor": str(t.dtype), "shape": list(t.shape), "sha": _sha(t.view(torch.uint8).numpy().tobytes()
                                                                         if t.numel() else b"")}
    if isinstance(x, np.ndarray):
        a = np.ascontiguousarray(x)
        if a.dtype == object:
            return {"array": "object", "items": [digest(v, root) for v in a.tolist()]}
        return {"array": str(a.dtype), "shape": list(a.shape), "sha": _sha(a.tobytes())}
    if isinstance(x, pd.DataFrame):
        x = x.drop(columns=[c for c in x.columns if _volatile(c)])
        return {"frame": list(map(str, x.columns)), "rows": len(x), "sha": _sha(_norm(x.to_csv(index=True), root).encode())}
    if isinstance(x, dict):
        return {str(k): digest(v, root) for k, v in sorted(x.items(), key=lambda kv: str(kv[0])) if not _volatile(k)}
    if isinstance(x, (list, tuple)):
        return [digest(v, root) for v in x]
    if isinstance(x, float):
        return {"float": float(x).hex()}
    if isinstance(x, (np.floating,)):
        return {"float": float(x).hex()}
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, str):
        return _norm(x, root)
    if isinstance(x, Path):
        return _norm(str(x), root)
    return x


def _norm(s: str, root) -> str:
    """実行の場所の文字列を置き換える（root は文字列か，(文字列, 置き換え) の組の列）．"""
    if not root:
        return s
    pairs = [(root, "<root>")] if isinstance(root, str) else list(root)
    for old, new in pairs:
        s = s.replace(old, new)
    return s


def file_digest(path: Path, root: str | None = None) -> Any:
    import pandas as pd

    suf = path.suffix
    if suf == ".parquet":
        return digest(pd.read_parquet(path), root)
    if suf == ".csv":
        return {"text": _sha(_norm(path.read_text(encoding="utf-8"), root).encode())}
    if suf == ".json":
        return digest(json.loads(path.read_text(encoding="utf-8")), root)
    if suf in (".pt", ".pth"):
        return digest(torch.load(path, map_location="cpu", weights_only=False), root)
    if suf == ".npz":
        with np.load(path, allow_pickle=True) as z:
            return {k: digest(z[k], root) for k in sorted(z.files)}
    if suf == ".tar":
        out = {}
        with tarfile.open(path) as tf:
            for m in tf.getmembers():
                if m.isfile():
                    out[m.name] = _sha(tf.extractfile(m).read())
        return out
    return {"bytes": _sha(path.read_bytes())}


def tree_digest(base: Path, root: str | None = None, skip: tuple[str, ...] = ()) -> dict:
    """``base`` の下のすべてのファイルの要約（相対の名前 → 要約）．``skip`` の拡張子・名前は除く．"""
    out = {}
    for p in sorted(base.rglob("*")):
        if p.is_file() and p.suffix not in skip and p.name not in skip:
            out[str(p.relative_to(base))] = file_digest(p, root)
    return out


def check(name: str, record: Any) -> None:
    """基準と比べる（``PATHSSL_EVAL_GOLDEN_WRITE`` なら基準を書く）．"""
    path = EVAL_DIR / f"{name}.json"
    got = json.loads(json.dumps(record, ensure_ascii=False, sort_keys=True))
    if os.environ.get(WRITE_ENV) == "1":
        EVAL_DIR.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(got, ensure_ascii=False, indent=1, sort_keys=True) + "\n", encoding="utf-8")
        return
    assert path.is_file(), f"評価の回帰の基準がない: {path}"
    want = json.loads(path.read_text(encoding="utf-8"))
    diff = _diff(want, got)
    assert not diff, f"{name}: 評価の基準と違う所 {len(diff)} 件\n" + "\n".join(diff[:40])


def _diff(a, b, where: str = "") -> list[str]:
    if isinstance(a, dict) and isinstance(b, dict):
        out = []
        for k in sorted(set(a) | set(b)):
            if k not in b:
                out.append(f"{where}/{k}: 今の値にない")
            elif k not in a:
                out.append(f"{where}/{k}: 基準にない")
            else:
                out += _diff(a[k], b[k], f"{where}/{k}")
        return out
    if isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
        out = []
        for i, (x, y) in enumerate(zip(a, b)):
            out += _diff(x, y, f"{where}[{i}]")
        return out
    return [] if a == b else [f"{where}: {a!r} → {b!r}"[:300]]
