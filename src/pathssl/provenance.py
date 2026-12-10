"""コードの出所: git の作業ツリーの状態（学習の run_info と評価の結果に書く）．"""

from __future__ import annotations

from pathlib import Path


def code_state(path: Path) -> dict:
    """``path`` を含む git の作業ツリーの状態: ``repo``（作業ツリーの場所．git の外なら None），``commit``，``dirty``（追跡する
    ファイルの変更か追跡しないファイルがあるか），``diff_sha256``（``git diff HEAD --binary`` の SHA-256．汚れていなければ
    空の差分のハッシュ）．取れない値は None．"""
    import hashlib
    import subprocess

    def run(cmd: list[str], text: bool = True):
        try:
            r = subprocess.run(cmd, capture_output=True, text=text, timeout=60, cwd=path)
            return r.stdout if r.returncode == 0 else None
        except Exception:  # noqa: BLE001
            return None

    top = run(["git", "rev-parse", "--show-toplevel"])
    if not top:
        return {"repo": None, "commit": None, "dirty": None, "diff_sha256": None}
    status = run(["git", "status", "--porcelain"])
    diff = run(["git", "diff", "HEAD", "--binary"], text=False)
    return {"repo": Path(top.strip()), "commit": (run(["git", "rev-parse", "HEAD"]) or "").strip() or None,
            "dirty": None if status is None else bool(status.strip()),
            "diff_sha256": None if diff is None else hashlib.sha256(diff).hexdigest()}


def code_commit() -> str:
    """読み込んだ pathssl の場所の git のコミット（取れなければ空）．"""
    return code_state(Path(__file__).resolve().parent)["commit"] or ""
