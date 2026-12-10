"""gdc-download の取得の本体．選んだスライドの SVS を GDC から取り，md5 を照合して ``<置き場>/<slide_id>/<file_name>`` に置く（失敗した分は取り直す）．"""

from __future__ import annotations

import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd

from pathssl.data.core.files import atomic_write_json
from pathssl.data.core.layout import read_json
from pathssl.data.core.log import get_logger
from pathssl.data.core.progress import Progress, human_bytes, human_duration
# ``run_gdc_download`` の中に ``fetch`` という名前の入れ子の関数があるので，``fetch`` モジュールは名前で import する
from pathssl.data.sources.fetch import DONE_NAME, DownloadError, gdc_download_file

_log = get_logger("gdc-download")


def done_marker(dest_root: Path, slide_id: str) -> Path:
    return dest_root / slide_id / DONE_NAME


def run_gdc_download(
    todo: pd.DataFrame, *, cfg, dest_root: Path, log_file: Path, parallel: int, per_file: int, passes: int, pass_wait: float, write_markers: bool
) -> int:
    """``todo`` のスライドの SVS を GDC から取る（``parallel`` 個のファイルを同時に，1 ファイルあたり ``per_file`` 本の接続で）．

    失敗したスライドは，``passes`` 回まで ``pass_wait`` 秒待って取り直す．失敗が残れば 1，なければ 0 を返す．
    """
    dcfg = cfg.at("gdc.download")
    total_bytes = int(todo["file_size"].sum())
    _log.info("GDC から %d 枚（%s）を取る: 同時 %d ファイル × %d 接続，置き場 %s", len(todo), human_bytes(total_bytes), parallel, per_file, dest_root)
    pg = Progress(len(todo), label="gdc-download", total_bytes=total_bytes, path=log_file.with_name(f"{log_file.stem}-progress.json"),
                  milestones=(25, 50, 75, 100), log=_log)
    stop = threading.Event()
    t0 = time.time()

    def fetch(rec) -> bool:
        dest = dest_root / rec.slide_id / rec.file_name
        try:
            res = gdc_download_file(
                rec.slide_id, dest, size=int(rec.file_size), md5_hex=str(rec.md5sum), api=cfg.at("gdc.api_url"),
                connections=per_file, chunk_bytes=int(dcfg.get("chunk_bytes", 8 << 20)), tries=int(dcfg.get("tries", 6)),
                timeout=float(dcfg.get("timeout_s", 120)), stop=stop, on_chunk=lambda n: pg.advance(0, n),
            )
        except DownloadError as e:
            _log.error("%s: 取得に失敗: %s", rec.slide_barcode, e)
            return False
        except Exception:  # noqa: BLE001  想定外でも次のスライドへ進む（最後に終了コード 1）
            _log.exception("%s: 想定外のエラー", rec.slide_barcode)
            return False
        if not res.skipped:
            _log.info("%s: %s（%.1f MB/s）", rec.slide_barcode, human_bytes(res.bytes), res.bytes / max(res.seconds, 1e-9) / 1e6)
        marker = done_marker(dest_root, rec.slide_id)
        if write_markers and not (res.skipped and read_json(marker)):
            atomic_write_json(marker, {
                "slide_id": rec.slide_id, "slide_barcode": rec.slide_barcode, "file_name": rec.file_name, "bytes": int(rec.file_size),
                "md5": str(rec.md5sum), "finished_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            })
        pg.advance(1, int(rec.file_size) if res.skipped else 0)
        return True

    pending = list(todo.itertuples())
    position = {rec.slide_id: i for i, rec in enumerate(pending)}
    failed: list = []
    try:
        for attempt in range(1, passes + 1):
            if attempt > 1:
                _log.warning("失敗した %d 枚を %s 待って取り直す（%d/%d 回目）", len(pending), human_duration(pass_wait), attempt, passes)
                if stop.wait(pass_wait):
                    break
            failed = []
            with ThreadPoolExecutor(max_workers=parallel, thread_name_prefix="gdcfile") as ex:
                futures = {ex.submit(fetch, rec): rec for rec in pending}
                try:
                    for fu in as_completed(futures):
                        if not fu.result():
                            failed.append(futures[fu])
                except BaseException:
                    stop.set()  # 実行中のファイルは次のチャンクの前で止まり，待っている分は取りに行かない
                    for fu in futures:
                        fu.cancel()
                    raise
            failed.sort(key=lambda rec: position[rec.slide_id])
            if not failed:
                break
            pending = failed
        if failed:
            pg.advance(len(failed), failed=True)  # 取り直しを尽くしても取れなかったものだけを，失敗として数える
    finally:
        pg.finish()
    _log.info("GDC の取得を終えた（失敗 %d，%s）", len(failed), human_duration(time.time() - t0))
    return 1 if failed else 0
