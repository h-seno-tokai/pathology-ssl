"""評価の回帰の基準（``tests/golden/eval/<名前>.json``）: 評価の試験が出した数値・表・ファイルの要約（値のハッシュ）．

基準はコードを変えてから作り直さない．作るときは，基準にするコードの src を ``PYTHONPATH`` に置き，環境変数 ``PATHSSL_EVAL_GOLDEN_WRITE=1`` で評価の試験を回す（``check`` が基準を書く）．ふだんは
``check`` が基準と比べる（基準が無ければ失敗）．値はビット単位で比べる（浮動小数は IEEE の表現の 16 進の文字列）．

``PATHSSL_GOLDEN_TOLERANT=1`` を与えたときだけ（``PATHSSL_GOLDEN_STRICT=1`` があればビット単位のまま），学習の基準
（``tests/golden/<系統>.json``）と同じく近さで比べる（``_near``）．CPU の命令セットや PyTorch・NumPy・scikit-learn の版が
違うと，和の順や反復の解の丸めが変わり，末尾のビットがずれるため．近さで比べるときも，少なくとも次は確かめる．

- 構造: 辞書のキー（出たファイルの名前，表の列と記録の項目の名前），リストの長さ
- 型と形: 表の列の名前と行の数，テンソル・配列の型と形，ファイルの種類（要約の形）
- 整数，真偽，None，ハッシュでない文字列（ラベル，選んだモデルの名前など）は一致
- 浮動小数（``{"float": ...}``）は数に戻して，相対と絶対の許容の中にあること（``FLOAT_RTOL``，``FLOAT_ATOL``．正則化の
  弱い C（C > 1）で学習した線形の識別器の検証の値は ``WEAK_C_RTOL``）

表・配列・テンソル・ファイルのバイト列のハッシュ（``sha``，``bytes``，``text``，tar の中のファイル）は，近さを測れないので
比べない（違っても通す）．その中身の数値は，同じ試験が記録する浮動小数の要約（損失の推移，選んだ C と検証の値など）と，
各試験の中の assert が支える．

ファイルの要約: parquet と csv は表の文字列，json は正規化した文字列，``.pt`` は中身（テンソルは型・形・バイト列），
tar は中のファイルの名前とバイト列．実行の場所の絶対パスは ``<root>`` に置き換え，計った時間の列とキー（``VOLATILE``）は除く．
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import tarfile
from pathlib import Path
from typing import Any

import numpy as np
import torch

EVAL_DIR = Path(__file__).resolve().parents[1] / "golden" / "eval"
WRITE_ENV = "PATHSSL_EVAL_GOLDEN_WRITE"
HASH_CHARS = 24
VOLATILE = ("seconds", "time", "elapsed", "commit")  # 計った時間とコードのコミットの列とキー（要約から除く）
TOLERANT_ENV, STRICT_ENV = "PATHSSL_GOLDEN_TOLERANT", "PATHSSL_GOLDEN_STRICT"

# 近さで比べるときの浮動小数の許容（|a − b| ≤ rtol · max(|a|, |b|) + atol）．
# 別の CPU と版で出た差は，損失の推移，計数の誤差，報告の値，選んだ C の検証の値で相対 1.5e-5 以下だった（float32 の丸めが
# 数回の更新で積もった大きさ）．相対 1e-3（学習の基準の ``close`` と同じ）はその 50 倍ほどの余裕を持ちつつ，値が 0.1 % を
# 超えて変わる回帰を捕まえる．絶対の 1e-6 は 0 に近い値（差の指標など）のため．
FLOAT_RTOL, FLOAT_ATOL = 1e-3, 1e-6
# 正則化の弱い C（C > 1）で学習した線形の識別器の検証の値．反復の回数の上限で止まる（収束しない）ので，丸めの差が解の
# 違いに育つ．別の CPU と版で C = 100 の Dice が相対 1.5 % ずれた．この値だけ相対 5e-2（観測の 3 倍ほど）で比べ，5 % を
# 超える変化（識別器が壊れたなど）を捕まえる．選ばれた C と，C ≤ 1 の値は ``FLOAT_RTOL`` のまま比べるので，識別器と評価の
# 細かい回帰はそちらで捕まえる．
WEAK_C_RTOL = 5e-2
_WEAK_C = re.compile(r"/val_dice/([^/]+)/float$")
HASH_KEYS = ("sha", "bytes", "text")  # 値の要約のハッシュ（近さを測れない）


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
    near = tolerant()
    diff = _diff(want, got, near=near)
    how = "近さで比べて" if near else "ビット単位で比べて"
    assert not diff, f"{name}: 評価の基準と{how}違う所 {len(diff)} 件\n" + "\n".join(diff[:40])


def tolerant() -> bool:
    """近さで比べるか（``PATHSSL_GOLDEN_TOLERANT=1`` があり，``PATHSSL_GOLDEN_STRICT=1`` がないとき）．"""
    return os.environ.get(TOLERANT_ENV) == "1" and os.environ.get(STRICT_ENV) != "1"


def _diff(a, b, where: str = "", near: bool = False) -> list[str]:
    """違う所の一覧．``near`` が偽ならすべての葉をそのまま比べ，真なら ``_near`` の規則で比べる．"""
    if isinstance(a, dict) and isinstance(b, dict):
        out = []
        tar = near and where.endswith(".tar")  # tar の要約（中のファイルの名前 → バイト列のハッシュ）
        for k in sorted(set(a) | set(b)):
            if k not in b:
                out.append(f"{where}/{k}: 今の値にない")
            elif k not in a:
                out.append(f"{where}/{k}: 基準にない")
            elif near and (tar or k in HASH_KEYS) and isinstance(a[k], str) and isinstance(b[k], str):
                continue  # ハッシュは近さを測れないので比べない（キーがあることは上で確かめた）
            elif near and k == "float" and isinstance(a[k], str) and isinstance(b[k], str):
                if not _near(a[k], b[k], _rtol(f"{where}/{k}")):
                    out.append(f"{where}/{k}: {float.fromhex(a[k])!r} → {float.fromhex(b[k])!r}（{a[k]!r} → {b[k]!r}）")
            else:
                out += _diff(a[k], b[k], f"{where}/{k}", near)
        return out
    if isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
        out = []
        for i, (x, y) in enumerate(zip(a, b)):
            out += _diff(x, y, f"{where}[{i}]", near)
        return out
    # 葉（整数，真偽，None，文字列）と，長さの違うリストは一致を求める
    return [] if a == b else [f"{where}: {a!r} → {b!r}"[:300]]


def _rtol(where: str) -> float:
    m = _WEAK_C.search(where)
    try:
        weak = m is not None and float(m.group(1)) > 1.0
    except ValueError:
        weak = False
    return WEAK_C_RTOL if weak else FLOAT_RTOL


def _near(a: str, b: str, rtol: float) -> bool:
    """16 進の表現の浮動小数 2 つが近いか（NaN どうし，同じ符号の無限大どうしは同じとみなす）．"""
    if a == b:
        return True
    x, y = float.fromhex(a), float.fromhex(b)
    if math.isnan(x) or math.isnan(y) or math.isinf(x) or math.isinf(y):
        return (math.isnan(x) and math.isnan(y)) or x == y
    return abs(x - y) <= rtol * max(abs(x), abs(y)) + FLOAT_ATOL
