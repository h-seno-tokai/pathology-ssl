"""GrandQC のマスク（Zenodo のレコード）の取得・検証・展開と，置き場の PNG の索引．

マスクは Zenodo のレコードに tar（プロジェクトごと，一部は ``_2`` に分割）で置かれている．

- ``fetch_record`` / ``parse_record``: レコードのファイル一覧（名前・大きさ・md5・URL）．取得結果は保存して使い回す
- ``download_tars``: Range 要求の並列取得．``.<名前>.part`` に書き，完了した範囲を記録するので途中から再開でき，
  md5 が合ってから置き換える
- ``extract_tar``: 冪等な展開．大きさの合うファイルは触らず，欠けたものや途中で切れたものだけを書き直す
- ``sync_tars``: tar ごとの状態（展開済み・検証済み・取得途中・欠けている…）を判定し，必要なものだけ取得・検証・展開する
- ``index_frame``: 置き場にある ``*_mask.png`` の一覧（SVS のファイル名 → パス，大きさ）

置き場の直下に印を置く: ``.md5ok_<tar>``（md5 を確かめた），``.extracted_<tar>``（展開を終えた）．
印のない tar が，最近まで書き込まれていた（別のプロセスが取得中かもしれない）ときは触らない．
マスクも GrandQC のコードも本リポジトリには含めない．取得するだけである．
"""

from __future__ import annotations

import contextlib
import fcntl
import hashlib
import json
import os
import shutil
import tarfile
import threading
import time
from collections.abc import Callable, Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath

import pandas as pd

from pathssl.data.core import net
from pathssl.data.core.files import atomic_write_json, atomic_write_text
from pathssl.data.core.log import get_logger
from pathssl.data.core.progress import human_bytes, human_duration
from pathssl.data.masks.match import MASK_SUFFIX, MaskIndex

ZENODO_API = "https://zenodo.org/api"
DEFAULT_CHUNK = 32 << 20  # 32 MiB

_log = get_logger("grandqc")

# (URL, 開始位置, 長さ) -> (本文, 全体の大きさ)
Fetcher = Callable[[str, int, int], tuple[bytes, int | None]]


class ChecksumError(RuntimeError):
    """md5 が合わない．"""


class LockedError(RuntimeError):
    """別のプロセスが同じ置き場を使っている．"""


# --------------------------------------------------------------------------- レコード


@dataclass(frozen=True)
class RecordFile:
    key: str  # 例 BRCA.tar
    size: int
    md5: str  # 16 進
    url: str

    @property
    def stem(self) -> str:
        return self.key.removesuffix(".tar")


def parse_record(record: dict, *, api: str = ZENODO_API) -> list[RecordFile]:
    """Zenodo のレコード（``/api/records/<id>`` の JSON）から tar の一覧を作る（名前の昇順）．"""
    rid = record.get("id") or record.get("recid")
    out: list[RecordFile] = []
    for f in record.get("files") or []:
        key = f.get("key") or f.get("filename")
        if not key or not key.endswith(".tar"):
            continue
        checksum = str(f.get("checksum") or "")
        algo, _, digest = checksum.partition(":")
        if algo.lower() != "md5" or not digest:
            raise ValueError(f"{key}: md5 のチェックサムがない（{checksum!r}）")
        url = (f.get("links") or {}).get("self") or f"{api}/records/{rid}/files/{key}/content"
        out.append(RecordFile(key=key, size=int(f["size"]), md5=digest.lower(), url=url))
    return sorted(out, key=lambda x: x.key)


def fetch_record(record_id: int | str, cache_path: str | os.PathLike, *, api: str = ZENODO_API, refresh: bool = False) -> dict:
    """レコードの JSON．保存済みならそれを使い（公開済みのレコードのファイルは変わらない），なければ Zenodo から取って保存する．"""
    cache_path = Path(cache_path)
    if not refresh and cache_path.exists():
        try:
            record = json.loads(cache_path.read_text(encoding="utf-8"))
            if record.get("files"):
                return record
        except (OSError, json.JSONDecodeError):
            pass
    record = net.get_json(f"{api}/records/{record_id}", timeout=60.0)
    atomic_write_json(cache_path, record)
    return record


# --------------------------------------------------------------------------- 印・ロック


def extracted_marker(masks_dir: Path, name: str) -> Path:
    return masks_dir / f".extracted_{name}"


def md5ok_marker(masks_dir: Path, name: str) -> Path:
    return masks_dir / f".md5ok_{name}"


@contextlib.contextmanager
def masks_lock(masks_dir: str | os.PathLike) -> Iterator[None]:
    """置き場を排他的に使う（同じ置き場への ``masks`` の二重起動を防ぐ）．"""
    masks_dir = Path(masks_dir)
    masks_dir.mkdir(parents=True, exist_ok=True)
    fd = os.open(masks_dir / ".masks.lock", os.O_RDWR | os.O_CREAT, 0o644)
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as e:
            raise LockedError(f"別の masks が {masks_dir} を使っている") from e
        yield
    finally:
        os.close(fd)


def md5_file(path: str | os.PathLike, chunk: int = 8 << 20) -> str:
    h = hashlib.md5()
    with open(path, "rb") as fh:
        while True:
            buf = fh.read(chunk)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


# --------------------------------------------------------------------------- 取得（Range 要求の並列）


@dataclass
class _Part:
    """取得途中の tar 1 本（``.<名前>.part`` と，完了した範囲の記録 ``.<名前>.part.json``）．"""

    file: RecordFile
    part: Path
    side: Path
    chunk: int
    done: set[int] = field(default_factory=set)
    fd: int = -1
    lock: threading.Lock = field(default_factory=threading.Lock)

    @property
    def n_chunks(self) -> int:
        return -(-self.file.size // self.chunk)

    def bounds(self, i: int) -> tuple[int, int]:
        start = i * self.chunk
        return start, min(self.chunk, self.file.size - start)

    def save_progress(self) -> None:
        atomic_write_json(
            self.side, {"size": self.file.size, "chunk": self.chunk, "md5": self.file.md5, "done": sorted(self.done)}, indent=None
        )

    def discard(self) -> None:
        if self.fd >= 0:
            os.close(self.fd)
            self.fd = -1
        self.part.unlink(missing_ok=True)
        self.side.unlink(missing_ok=True)


def _open_part(masks_dir: Path, f: RecordFile, chunk: int) -> _Part:
    """途中のファイルがあれば完了済みの範囲を引き継ぎ，なければ新しく作る（大きさを確保する）．"""
    st = _Part(f, masks_dir / f".{f.key}.part", masks_dir / f".{f.key}.part.json", chunk)
    reuse = False
    if st.part.exists() and st.side.exists():
        try:
            meta = json.loads(st.side.read_text(encoding="utf-8"))
            reuse = (
                meta.get("size") == f.size
                and meta.get("chunk") == chunk
                and meta.get("md5") == f.md5
                and st.part.stat().st_size == f.size
            )
            if reuse:
                st.done = {int(i) for i in meta["done"] if 0 <= int(i) < st.n_chunks}
        except (OSError, ValueError, KeyError, TypeError):
            reuse = False
    if not reuse:
        st.part.unlink(missing_ok=True)
        st.side.unlink(missing_ok=True)
        st.done = set()
    st.fd = os.open(st.part, os.O_RDWR | os.O_CREAT, 0o644)
    if os.fstat(st.fd).st_size != f.size:
        os.ftruncate(st.fd, f.size)
    return st


def _default_fetcher(tries: int, timeout: float) -> Fetcher:
    def fetch(url: str, start: int, length: int) -> tuple[bytes, int | None]:
        return net.range_get(url, start, length, tries=tries, timeout=timeout)

    return fetch


def download_tars(
    masks_dir: str | os.PathLike,
    files: Sequence[RecordFile],
    *,
    connections: int = 24,
    chunk: int = DEFAULT_CHUNK,
    tries: int = 8,
    timeout: float = 120.0,
    fetch: Fetcher | None = None,
    report_every: float = 30.0,
) -> dict[str, str | None]:
    """``files`` を Range 要求で並列に取る．戻り値は tar の名前 → エラー（成功は None）．

    すべての tar の範囲を 1 つのプールに入れるので，tar の切れ目で接続が遊ばない．
    完了した範囲は ``.<名前>.part.json`` に残るので，止まっても再実行で続きから取る．
    全範囲が揃った tar は md5 を確かめ，合えば ``<名前>`` に置き換えて ``.md5ok_<名前>`` を作る．
    合わなければ取得途中のファイルを捨てる（再実行は最初から）．
    """
    masks_dir = Path(masks_dir)
    fetch = fetch or _default_fetcher(tries, timeout)
    parts = {f.key: _open_part(masks_dir, f, chunk) for f in files}
    errors: dict[str, str | None] = {f.key: None for f in files}
    todo = [(st, i) for st in parts.values() for i in range(st.n_chunks) if i not in st.done]
    total = sum(st.bounds(i)[1] for st, i in todo)
    progress = {"bytes": 0}
    plock = threading.Lock()
    t0 = time.time()
    stop = threading.Event()
    _log.info("取得: %d 本，%d 範囲，%s（接続 %d）", len(files), len(todo), human_bytes(total), connections)

    def job(st: _Part, i: int) -> None:
        start, length = st.bounds(i)
        body, _ = fetch(st.file.url, start, length)
        if len(body) != length:
            raise net.NetworkError(f"short read {len(body)} < {length}", url=st.file.url)
        os.pwrite(st.fd, body, start)
        with st.lock:
            st.done.add(i)
            st.save_progress()
        with plock:
            progress["bytes"] += length

    def reporter() -> None:
        while not stop.wait(report_every):
            with plock:
                b = progress["bytes"]
            dt = max(time.time() - t0, 1e-6)
            rate = b / dt
            eta = (total - b) / rate if rate > 0 else float("inf")
            _log.info("  %s / %s（%s/s，残り %s）", human_bytes(b), human_bytes(total), human_bytes(rate), human_duration(eta) if eta != float("inf") else "?")

    if todo:
        threading.Thread(target=reporter, daemon=True).start()
    try:
        with ThreadPoolExecutor(max_workers=max(1, connections)) as ex:
            futs = {ex.submit(job, st, i): st for st, i in todo}
            try:
                for fu in as_completed(futs):
                    exc = fu.exception()
                    if exc is not None and errors[futs[fu].file.key] is None:
                        errors[futs[fu].file.key] = f"{type(exc).__name__}: {exc}"
                        _log.error("%s の取得に失敗: %s", futs[fu].file.key, errors[futs[fu].file.key])
            except BaseException:
                ex.shutdown(wait=False, cancel_futures=True)
                raise
    finally:
        stop.set()
    for key, st in parts.items():
        try:
            if errors[key] is None and len(st.done) != st.n_chunks:
                errors[key] = f"取得が完了していない（{len(st.done)}/{st.n_chunks} 範囲）"
            if errors[key] is None:
                errors[key] = _finalize(masks_dir, st)
        finally:
            if st.fd >= 0:
                os.close(st.fd)
                st.fd = -1
    return errors


def _finalize(masks_dir: Path, st: _Part) -> str | None:
    """全範囲が揃った ``.part`` の md5 を確かめ，合えば置き換える．エラーなら説明を返す（取得途中のファイルは捨てる）．"""
    f = st.file
    os.fsync(st.fd)
    got = md5_file(st.part)
    if got != f.md5:
        st.discard()
        _log.error("%s の md5 が合わない（%s，期待 %s）．取得途中のファイルを捨てた", f.key, got, f.md5)
        return f"md5 mismatch: {got} != {f.md5}"
    os.replace(st.part, masks_dir / f.key)
    atomic_write_text(md5ok_marker(masks_dir, f.key), f.md5 + "\n")
    st.side.unlink(missing_ok=True)
    _log.info("%s を取得した（%s，md5 一致）", f.key, human_bytes(f.size))
    return None


# --------------------------------------------------------------------------- 展開（冪等）


@dataclass(frozen=True)
class ExtractResult:
    n_files: int
    n_written: int
    n_skipped: int
    n_ignored: int  # 通常のファイルでないもの，置き場の外や隠しファイルに出るもの
    bytes_written: int


def _member_target(dest: Path, name: str) -> Path | None:
    """tar のメンバー名から展開先を決める．絶対パス・``..``・置き場直下のファイル・隠しファイルは None（展開しない）．"""
    p = PurePosixPath(name)
    parts = p.parts
    if p.is_absolute() or len(parts) < 2 or any(x in ("..", "") or x.startswith(".") for x in parts):
        return None
    return dest.joinpath(*parts)


def extract_tar(tar_path: str | os.PathLike, dest: str | os.PathLike, *, marker: Path | None = None) -> ExtractResult:
    """tar を ``dest`` に展開する．大きさが合うファイルは書き直さず，欠けたものや途中で切れたものだけを書く．

    1 ファイルずつ ``.part`` に書いて置き換えるので，途中で止まっても欠けたファイルが完成品として残らない．
    ``marker`` を渡すと，全ファイルが揃ったときにその印を作る．
    """
    dest = Path(dest)
    n = written = skipped = ignored = 0
    nbytes = 0
    with tarfile.open(tar_path, "r:") as tf:
        for m in tf:
            if not m.isfile():
                if not m.isdir():
                    ignored += 1
                continue
            target = _member_target(dest, m.name)
            if target is None:
                ignored += 1
                _log.warning("%s: 展開しないメンバー %r", Path(tar_path).name, m.name)
                continue
            n += 1
            if target.exists() and target.stat().st_size == m.size:
                skipped += 1
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            tmp = target.with_name(f".{target.name}.part-{os.getpid()}-{threading.get_ident()}")
            src = tf.extractfile(m)
            try:
                with open(tmp, "wb") as out:
                    shutil.copyfileobj(src, out, 1 << 20)
                os.utime(tmp, (m.mtime, m.mtime))
                os.replace(tmp, target)
            finally:
                tmp.unlink(missing_ok=True)
            written += 1
            nbytes += m.size
    if marker is not None:
        atomic_write_text(marker, f"{n} files\n")
    return ExtractResult(n, written, skipped, ignored, nbytes)


# --------------------------------------------------------------------------- 状態の判定と同期


@dataclass
class TarStatus:
    name: str
    size: int
    state: str  # extracted / verified / unverified / busy / partial / missing / corrupt / failed
    note: str = ""

    @property
    def done(self) -> bool:
        return self.state == "extracted"


def classify_tar(masks_dir: Path, f: RecordFile, *, busy_s: float = 120.0, now: float | None = None, verify: bool = False) -> TarStatus:
    """tar 1 本の状態を（md5 を計算せずに）判定する．

    - ``extracted``: ``.extracted_<名前>`` がある（``verify`` が真で tar が手元にあるときは展開を確かめ直す）
    - ``verified``: tar があり，大きさが合い，``.md5ok_<名前>`` の md5 がレコードと一致
    - ``unverified``: tar があり大きさが合うが印がない（md5 を計算する）
    - ``busy``: 印がなく，最近（``busy_s`` 秒以内）書き込まれている．別のプロセスが取得中かもしれないので触らない
    - ``partial``: tar があるが大きさが合わない
    - ``missing``: tar がない
    """
    now = time.time() if now is None else now
    tar = masks_dir / f.key
    have = tar.exists()
    if extracted_marker(masks_dir, f.key).exists() and not (verify and have):
        return TarStatus(f.key, f.size, "extracted")
    if not have:
        return TarStatus(f.key, f.size, "missing")
    st = tar.stat()
    marker = md5ok_marker(masks_dir, f.key)
    marked = False
    if marker.exists():
        with contextlib.suppress(OSError):
            marked = marker.read_text(encoding="utf-8").strip().lower() == f.md5
    if marked and st.st_size == f.size:
        return TarStatus(f.key, f.size, "verified")
    if now - st.st_mtime < busy_s:
        return TarStatus(f.key, f.size, "busy", f"{int(now - st.st_mtime)} 秒前に更新されている（別の取得が書き込み中かもしれない）")
    if st.st_size != f.size:
        return TarStatus(f.key, f.size, "partial", f"大きさが合わない（{st.st_size} / {f.size}）")
    return TarStatus(f.key, f.size, "unverified")


def sync_tars(
    masks_dir: str | os.PathLike,
    files: Sequence[RecordFile],
    *,
    download: bool = True,
    extract: bool = True,
    verify: bool = False,
    connections: int = 24,
    chunk: int = DEFAULT_CHUNK,
    tries: int = 8,
    timeout: float = 120.0,
    busy_s: float = 120.0,
    fetch: Fetcher | None = None,
    report_every: float = 30.0,
) -> list[TarStatus]:
    """``files`` の各 tar を，取得 → md5 検証 → 展開の順に，必要なものだけ進める．戻り値は tar ごとの最終的な状態．"""
    masks_dir = Path(masks_dir)
    masks_dir.mkdir(parents=True, exist_ok=True)
    status = {f.key: classify_tar(masks_dir, f, busy_s=busy_s, verify=verify) for f in files}
    by_key = {f.key: f for f in files}
    for s in status.values():
        _log.info("  %-14s %-10s %s", s.name, s.state, s.note)

    # 1. 印のない tar の md5
    unverified = [k for k, s in status.items() if s.state == "unverified"]
    if unverified:
        _log.info("md5 を計算する: %d 本", len(unverified))
        with ThreadPoolExecutor(max_workers=min(8, len(unverified))) as ex:
            futs = {ex.submit(md5_file, masks_dir / k): k for k in unverified}
            for fu in as_completed(futs):
                k = futs[fu]
                f = by_key[k]
                if fu.result() == f.md5:
                    atomic_write_text(md5ok_marker(masks_dir, k), f.md5 + "\n")
                    status[k] = TarStatus(k, f.size, "verified")
                else:
                    status[k] = TarStatus(k, f.size, "corrupt", "md5 が合わない")
                    _log.error("%s の md5 が合わない．取得し直す対象にする", k)

    # 2. 取得
    need = [by_key[k] for k, s in status.items() if s.state in ("missing", "partial", "corrupt")]
    if need and download:
        errors = download_tars(
            masks_dir, need, connections=connections, chunk=chunk, tries=tries, timeout=timeout, fetch=fetch, report_every=report_every
        )
        for f in need:
            if errors[f.key] is None:
                status[f.key] = TarStatus(f.key, f.size, "verified")
            else:
                status[f.key] = TarStatus(f.key, f.size, "failed", str(errors[f.key]))
    elif need:
        for f in need:
            _log.warning("%s は手元にない（--no-download）", f.key)

    # 3. 展開
    if extract:
        todo = [k for k, s in status.items() if s.state == "verified"]
        if todo:
            _log.info("展開する: %d 本", len(todo))
            with ThreadPoolExecutor(max_workers=min(4, len(todo))) as ex:
                futs = {ex.submit(extract_tar, masks_dir / k, masks_dir, marker=extracted_marker(masks_dir, k)): k for k in todo}
                for fu in as_completed(futs):
                    k = futs[fu]
                    try:
                        r = fu.result()
                    except (tarfile.TarError, OSError) as e:
                        status[k] = TarStatus(k, by_key[k].size, "failed", f"展開に失敗: {type(e).__name__}: {e}")
                        _log.error("%s の展開に失敗: %s", k, e)
                        continue
                    status[k] = TarStatus(k, by_key[k].size, "extracted", f"{r.n_files} ファイル（書いた {r.n_written}，既存 {r.n_skipped}）")
                    if r.n_written:
                        _log.info("%s を展開した: %d ファイル書いた（既存 %d）", k, r.n_written, r.n_skipped)
    return [status[f.key] for f in files]


# --------------------------------------------------------------------------- 索引


INDEX_COLUMNS = ["rel", "svs_name", "name", "barcode", "patient_id", "width", "height", "usable", "bytes"]


def index_frame(index: MaskIndex) -> pd.DataFrame:
    """置き場の ``*_mask.png`` の一覧．1 ファイル 1 行．

    ``svs_name``: マスクが対応する SVS のファイル名（``_mask.png`` を除いたもの，元の大文字小文字のまま）．
    ``name``: 照合に使う小文字の名前，``barcode`` / ``patient_id``: 名前から読めたスライドのバーコードか患者 ID（小文字），
    ``usable``: 展開が完了した 8 bit グレースケールの PNG．
    """
    rows = []
    for mf in index.files:
        p = index.root / mf.rel
        try:
            nbytes = p.stat().st_size
        except OSError:
            nbytes = None
        rows.append(
            {
                "rel": mf.rel,
                "svs_name": PurePosixPath(mf.rel).name[: -len(MASK_SUFFIX)],
                "name": mf.name,
                "barcode": mf.barcode,
                "patient_id": mf.patient,
                "width": mf.width,
                "height": mf.height,
                "usable": mf.usable,
                "bytes": nbytes,
            }
        )
    df = pd.DataFrame(rows, columns=INDEX_COLUMNS)
    df["width"] = pd.array(df["width"], dtype="Int64")
    df["height"] = pd.array(df["height"], dtype="Int64")
    df["bytes"] = pd.array(df["bytes"], dtype="Int64")
    df["usable"] = df["usable"].astype(bool)
    return df.sort_values("rel", kind="stable").reset_index(drop=True)
