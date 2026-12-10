"""idc-download の取得の本体．一覧のスライドの DICOM のインスタンスを GCS から取り，スライドごとに ``DONE.json`` を書く（失敗した分は取り直す）．"""

from __future__ import annotations

import threading
import time
from pathlib import Path

import pandas as pd

from pathssl.data.core.files import atomic_write_json
from pathssl.data.core.layout import read_json
from pathssl.data.core.log import get_logger
from pathssl.data.core.progress import Progress, human_bytes, human_duration
from pathssl.data.sources import fetch
from pathssl.data.sources.fetch import DONE_NAME

_log = get_logger("idc-download")


def slide_fetches(dest_root: Path, inst: pd.DataFrame) -> dict[str, list[fetch.Fetch]]:
    """スライドごとの取得依頼（``download`` が真のインスタンスだけ）．"""
    out: dict[str, list[fetch.Fetch]] = {}
    for sid, g in inst.groupby("slide_id", sort=False):
        out[str(sid)] = [
            fetch.Fetch(r.url, dest_root / str(sid) / f"{r.instance_uuid}.dcm", int(r.instance_size)) for r in g.itertuples(index=False)
        ]
    return out


def _present(f: fetch.Fetch) -> bool:
    return f.dest.is_file() and f.dest.stat().st_size == f.size


def run_idc_download(
    *, cfg, dest_root: Path, log_file: Path, ids: list[str], fetches: dict[str, list[fetch.Fetch]], barcode: dict[str, str], streams: int
) -> int:
    """``ids`` のスライドの DICOM のインスタンス（``fetches``）を GCS から ``streams`` 本のストリームで取り，揃ったスライドに ``DONE.json`` を書く．

    取り直せば直るかもしれない失敗は，``download.pass_wait_s`` 待って ``download.slide_passes`` 回まで取り直す．失敗が残れば 1，なければ 0 を返す．
    """
    dcfg = cfg.at("download")
    passes = 1 + int(dcfg["slide_passes"])
    waits = [float(w) for w in dcfg["pass_wait_s"]]
    dest_root.mkdir(parents=True, exist_ok=True)
    guard = fetch.DiskGuard(dest_root, int(cfg.at("batching.min_free_bytes")), poll_s=float(dcfg["guard_poll_s"]))
    stop = threading.Event()

    no_files = [sid for sid in ids if not fetches.get(sid)]
    for sid in no_files:
        _log.error("%s: IDC のインスタンスの一覧がない", barcode[sid])
    ids = [sid for sid in ids if fetches.get(sid)]
    n_removed = fetch.clean_stale_parts(dest_root)
    if n_removed:
        _log.info("前回の途中のファイル %d 個を消した", n_removed)
    total_bytes = sum(f.size or 0 for sid in ids for f in fetches[sid] if not _present(f))
    _log.info("IDC から %d 枚（%s）を %d ストリームで取る．置き場 %s", len(ids), human_bytes(total_bytes), streams, dest_root)
    pg = Progress(len(ids) + len(no_files), label="idc-download", total_bytes=total_bytes,
                  path=log_file.with_name(f"{log_file.stem}-progress.json"), milestones=(25, 50, 75, 100), log=_log)

    def mark_done(sid: str) -> None:
        files = fetches[sid]
        atomic_write_json(dest_root / sid / DONE_NAME, {
            "slide_id": sid, "slide_barcode": barcode[sid], "files": len(files), "bytes": sum(f.size or 0 for f in files),
            "finished_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        })

    def on_slide(o: fetch.SlideOutcome) -> None:
        if o.ok:
            mark_done(o.slide_id)
            pg.advance(1)
        else:
            _log.warning("%s: 取得に失敗: %s", barcode[o.slide_id], o.error)

    todo_ids = []
    for sid in ids:
        if all(_present(f) for f in fetches[sid]):
            if not read_json(dest_root / sid / DONE_NAME):
                mark_done(sid)
            pg.advance(1)
        else:
            todo_ids.append(sid)

    t0 = time.time()
    failed: dict[str, fetch.SlideOutcome] = {}
    pending = todo_ids
    try:
        for passno in range(1, passes + 1):
            if not pending:
                break
            outcomes = fetch.BatchDownloader(
                streams=streams, tries=int(dcfg["tries"]), timeout=float(dcfg["timeout_s"]), chunk=int(dcfg["chunk_bytes"]),
                guard=guard, stop=stop, on_chunk=lambda n: pg.advance(0, n), on_slide=on_slide,
            ).run([fetch.SlideFetch(sid, fetches[sid]) for sid in pending])
            failed.update({o.slide_id: o for o in outcomes if not o.ok})
            retry = [sid for sid in pending if sid in failed and failed[sid].retryable]
            if not retry or passno == passes:
                break
            wait_s = waits[min(passno - 1, len(waits) - 1)]
            _log.warning("取得に失敗した %d 枚（通信の失敗など）を %s 待って取り直す（%d/%d 回目）．例: %s", len(retry), human_duration(wait_s),
                         passno, passes - 1, failed[retry[0]].error)
            if stop.wait(wait_s):
                break
            for sid in retry:
                failed.pop(sid)  # 取り直して，成功すれば消える．失敗すれば，次の結果で入れ直す
            pending = retry
        n_failed = len(failed) + len(no_files)
        if n_failed:
            pg.advance(n_failed, failed=True)  # 取り直しを尽くしても取れなかったものだけを，失敗として数える
    except BaseException:
        stop.set()  # 実行中のストリームは次の読み出しの前で止まる
        raise
    finally:
        pg.finish()
    for sid, o in failed.items():
        _log.error("%s: 取得に失敗したまま: %s", barcode[sid], o.error)
    _log.info("IDC の取得を終えた（失敗 %d，%s）", n_failed, human_duration(time.time() - t0))
    return 1 if n_failed else 0
