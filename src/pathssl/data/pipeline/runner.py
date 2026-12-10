"""run サブコマンドの本体．バッチの計画，取得（1 バッチ先読み），タイル化，シャード，後始末，再開，進捗．

バッチ: 対象のスライドを ``sha256(ソルト|slide_id)`` の順に並べ（どのバッチにも各プロジェクトが混ざる），取得バイト数の累積が
``batching.batch_bytes`` を超える手前で切る．IDC から取るスライドのバッチが先で，GDC から取るスライドは最後のバッチにまとめる．
計画は初回に ``state/batches.json`` に保存し，以後は同じものを使う（マニフェストや設定が変わっていたら止まる）．

1 バッチの段階（印は ``state/batch/b<NNN>.<段階>.json``）:

    downloaded → tiled → sharded → done
    取得         タイル化   シャード   後始末（生データを消し，TRIM し，一時出力を消す）

再実行は印のある所から続ける．スライドの印（``state/slides/<slide_id>.json``）はタイル化の結果（tiled か excluded）．
取得に失敗したスライドは，バッチの最初の取得のあとに間をあけて取り直し（``download.slide_passes``），それでも失敗するものは
``download_failed`` で除外してバッチを続ける（取り直して直るかもしれない失敗が多すぎるときは，バッチを完了にせず止まる）．
最後に，取り直せるかもしれない除外が残っていれば終了コード 4 と取り直しのコマンドを出す．

取得は別スレッドで 1 バッチ先まで進める．ディスク上の生データのバッチ数が ``batching.max_raw_batches`` に達するか，
空きが ``batching.min_free_bytes`` を下回る間は，次のバッチの取得を始めない．
タイル化はプロセスプール（spawn）でスライドごとに行い，ワーカーが落ちたら残りを新しいプールでやり直す
（それでも落ちるなら，落ちたとき実行中だった可能性のあるスライドだけを 1 枚ずつ分けて試し，落とすものを ``tile_crashed`` で除外する．
``tiling.job_timeout_s`` を超えて終わらないものは ``tile_timeout``）．
"""

from __future__ import annotations

import json
import shutil
import threading
import time
from collections import Counter
from collections.abc import Callable, Sequence
from concurrent.futures.process import BrokenProcessPool
from pathlib import Path
from typing import Any

import pandas as pd

from pathssl.data.core.config import Workspace
from pathssl.data.core.files import atomic_write_parquet
from pathssl.data.core.layout import RunLayout, batch_name, read_json, write_mark
from pathssl.data.core.log import get_logger
from pathssl.data.core.progress import human_bytes, human_duration
from pathssl.data.pipeline import workers
from pathssl.data.pipeline.batches import Batch, add_retry_batches, load_or_create_batch_plan, plan_signature, print_plan
from pathssl.data.pipeline.marks import (
    DOWNLOAD_FAILED,
    FINAL_STATUSES,
    RETRYABLE_REASONS,
    mark_logged,
    redact_paths,
    redaction_pairs,
    slide_mark,
    stage_done,
)
from pathssl.data.pipeline.progress import RunProgress
from pathssl.data.pipeline.settings import RunOptions, RunSettings, tool_versions
from pathssl.data.shards import writer
from pathssl.data.sources import fetch
from pathssl.data.tiles import plan, render
from pathssl.data.tiles.align import RULE_PRECISION, RULE_RECALL, mark_align_rule
from pathssl.data.tiles.slide import find_slide_path

_log = get_logger("run")


# --------------------------------------------------------------------------- スライドの表（マニフェスト + 実行の結果）


def build_slides_table(
    manifest: pd.DataFrame, layout: RunLayout, batches: Sequence[Batch] | None, codes: Sequence[str], redact: Sequence[tuple[str, str]] = ()
) -> pd.DataFrame:
    """マニフェストの各行に，この実行の結果の列を足した表（1 スライド 1 行）．

    ``run_error``（実行時のエラー文）は，``redact``（``redaction_pairs``）でこの計算機のパスを置き換えてから載せる（表は公開用にコピーされる）．

    ``run_status``: ``tiled``／``excluded``（タイル化か取得で除外）／``pending``（対象だが未処理）／``not_run``（マニフェストで除外）．
    ``exclude_reason`` と ``included`` は，マニフェストの理由がなければ実行で除外した理由を入れて更新する．
    """
    df = manifest.copy().reset_index(drop=True)
    batch_of = {sid: b.index for b in (batches or []) for sid in b.slide_ids}
    run_columns = (
        "batch", "run_status", "run_reason", "run_error", "recipe_sha256", "align_iou", "align_iou_sat", "align_iou_hue", "align_iou_loose",
        "align_iou_nopen", "align_variant", "align_precision", "align_recall", "align_img_frac", "align_mask_frac", "align_rule", "align_level",
        "n_levels", "opened_width", "opened_height", "n_tiles_failed", "tile_seconds", "total_seconds",
    )
    cols: dict[str, list[Any]] = {k: [] for k in run_columns}
    for code in codes:
        cols[f"n_planned_{code}"] = []
        cols[f"n_written_{code}"] = []
    for sid, included in zip(df["slide_id"], df["included"]):
        mark = slide_mark(layout, sid)
        if mark is None:
            status = "pending" if included else "not_run"
            reason, error, align, opened, sec = "", "", {}, {}, {}
            planned = written = failed = {}
        else:
            status = mark["status"]
            reason, error = mark.get("reason", ""), redact_paths(str(mark.get("error", "")), redact)
            align, opened, sec = mark.get("align") or {}, mark.get("opened") or {}, mark.get("seconds") or {}
            planned, written, failed = mark.get("n_planned") or {}, mark.get("n_written") or {}, mark.get("n_failed") or {}
        cols["batch"].append(batch_of.get(sid))
        cols["run_status"].append(status)
        cols["run_reason"].append(reason)
        cols["run_error"].append(error)
        cols["recipe_sha256"].append((mark or {}).get("recipe_sha256", ""))
        cols["align_iou"].append(align.get("iou"))
        cols["align_iou_sat"].append(align.get("iou_sat"))
        cols["align_iou_hue"].append(align.get("iou_hue"))
        cols["align_iou_loose"].append(align.get("iou_loose"))
        cols["align_iou_nopen"].append(align.get("iou_nopen"))
        cols["align_variant"].append(align.get("variant") or "")
        cols["align_precision"].append(align.get("precision"))
        cols["align_recall"].append(align.get("recall"))
        cols["align_img_frac"].append(align.get("img_frac"))
        cols["align_mask_frac"].append(align.get("mask_frac"))
        cols["align_rule"].append(mark_align_rule(mark) if mark else "")
        cols["align_level"].append(align.get("level"))
        cols["n_levels"].append(len(opened.get("levels", [])) or None)
        cols["opened_width"].append(opened.get("width"))
        cols["opened_height"].append(opened.get("height"))
        cols["n_tiles_failed"].append(sum(failed.values()) if mark else None)
        cols["tile_seconds"].append(sec.get("tile"))
        cols["total_seconds"].append(sec.get("total"))
        for code in codes:
            cols[f"n_planned_{code}"].append(planned.get(code) if mark else None)
            cols[f"n_written_{code}"].append(written.get(code) if mark else None)
    for k, v in cols.items():
        if k in ("run_status", "run_reason", "run_error", "recipe_sha256", "align_variant", "align_rule"):
            df[k] = v
        elif k in ("align_iou", "align_iou_sat", "align_iou_hue", "align_iou_loose", "align_iou_nopen", "align_precision", "align_recall", "align_img_frac",
                   "align_mask_frac", "tile_seconds", "total_seconds"):
            df[k] = pd.array([float("nan") if x is None else float(x) for x in v], dtype="float64")
        else:
            df[k] = pd.array([pd.NA if x is None else int(x) for x in v], dtype="Int64")
    manifest_reason = df["exclude_reason"].fillna("").astype(str)
    df["exclude_reason"] = [m if m else r for m, r in zip(manifest_reason, df["run_reason"])]
    df["included"] = df["exclude_reason"] == ""
    return df


# --------------------------------------------------------------------------- 本体


class Pipeline:
    def __init__(
        self,
        ws: Workspace,
        layout: RunLayout,
        slides: pd.DataFrame,
        instances: pd.DataFrame,
        settings: RunSettings,
        opts: RunOptions,
        batches: list[Batch],
        table_base: pd.DataFrame | None = None,
    ) -> None:
        self.ws, self.layout, self.settings, self.opts, self.batches = ws, layout, settings, opts, batches
        self.slides = slides.set_index("slide_id", drop=False)
        # slides.parquet に載せる行（既定は，この実行で処理するスライド．本番は全スライドを渡す）
        self.table_base = slides if table_base is None else table_base
        self.instances = {sid: g for sid, g in instances.groupby("slide_id")} if len(instances) else {}
        self.recipe = settings.recipe()
        self.recipe_sha256 = render.recipe_sha256(self.recipe)
        self.versions = tool_versions()
        self.workers = int(opts.workers or settings.workers)
        self.streams = int(opts.streams or settings.streams)
        self.stop = threading.Event()
        self.prefetch_error: BaseException | None = None
        self.blocked: list[int] = []  # 取得できず（GDC のファイル待ち）処理できなかったバッチ
        self.progress: RunProgress | None = None
        self._reported: set[str] = set()  # 今回の実行で，進捗に数えたスライド
        self.guard = fetch.DiskGuard(layout.base, settings.min_free_bytes, poll_s=settings.guard_poll_s)

    # --- 取得 ---------------------------------------------------------------

    def _fetches(self, b: Batch, sid: str) -> list[fetch.Fetch]:
        inst = self.instances.get(sid)
        if inst is None or not len(inst):
            return []
        out = []
        for r in inst.itertuples(index=False):
            out.append(fetch.Fetch(r.url, self.layout.raw_slide(b.index, sid) / f"{r.instance_uuid}.dcm", int(r.instance_size)))
        return out

    @staticmethod
    def _files_present(files: Sequence[fetch.Fetch]) -> bool:
        return bool(files) and all(f.dest.is_file() and (f.size is None or f.dest.stat().st_size == f.size) for f in files)

    def _on_download(self, b: Batch, outcome: fetch.SlideOutcome) -> None:
        """スライドの取得の結果の印を書く．失敗は ``download_failed`` の除外の印（進捗に数えるのは，取り直しを尽くした後）．"""
        sid = outcome.slide_id
        if outcome.ok:
            write_mark(self.layout.download_state(sid), {"slide_id": sid, "batch": b.index, "bytes": outcome.bytes, "files": outcome.n_files, "seconds": round(outcome.seconds, 2)})
            return
        _log.warning("取得に失敗: %s（バッチ %d）: %s", sid, b.index, outcome.error)
        res = {"slide_id": sid, "slide_barcode": self.slides.loc[sid, "slide_barcode"], "batch": b.index, "status": "excluded", "reason": DOWNLOAD_FAILED,
               "error": outcome.error, "retryable": bool(outcome.retryable), "n_tiles": 0, "n_planned": {}, "n_written": {}, "n_failed": {}, "seconds": {}}
        write_mark(self.layout.slide_state(sid), res)

    def raw_ok(self, b: Batch) -> bool:
        """IDC のバッチの生データが揃っているか（取得の印のあるスライドの全ファイルが，大きさも合って在る）．"""
        if b.source == "gdc":
            return True
        for sid in b.slide_ids:
            if slide_mark(self.layout, sid) is not None:
                continue
            if not (read_json(self.layout.download_state(sid)) and self._files_present(self._fetches(b, sid))):
                return False
        return True

    def _prepare_fetches(self, b: Batch, only: set[str] | None = None) -> tuple[list[fetch.SlideFetch], int, list[str]]:
        """取る必要のあるスライドのファイル群．戻り値は (取るもの，済んでいる枚数，取得するインスタンスの一覧がなく取れないスライド)．

        終わったスライドは飛ばす．取得に失敗した印（``download_failed``）は消して取り直す（このバッチの取得が終わるまで）．
        """
        fetches: list[fetch.SlideFetch] = []
        n_have = 0
        no_files: list[str] = []
        for sid in b.slide_ids:
            if only is not None and sid not in only:
                continue
            mark = read_json(self.layout.slide_state(sid))
            if mark is not None and mark.get("status") in FINAL_STATUSES:
                if not (mark["status"] == "excluded" and mark.get("reason") == DOWNLOAD_FAILED):
                    continue
                self.layout.slide_state(sid).unlink(missing_ok=True)  # 取得の失敗は，このバッチの取得が終わるまで取り直す
            files = self._fetches(b, sid)
            if not files:
                no_files.append(sid)
                continue
            if read_json(self.layout.download_state(sid)) and self._files_present(files):
                n_have += 1
                continue
            self.layout.download_state(sid).unlink(missing_ok=True)
            fetches.append(fetch.SlideFetch(sid, files))
        return fetches, n_have, no_files

    def _download_pass(self, b: Batch, fetches: list[fetch.SlideFetch]) -> list[fetch.SlideOutcome]:
        assert self.progress is not None
        downloader = fetch.BatchDownloader(
            streams=self.streams, tries=self.settings.dl_tries, timeout=self.settings.dl_timeout, chunk=self.settings.dl_chunk,
            guard=self.guard, stop=self.stop, on_chunk=self.progress.download_chunk, on_slide=lambda o: self._on_download(b, o),
        )
        outcomes = downloader.run(fetches)
        self._check_stop()
        return outcomes

    def download_batch(self, b: Batch) -> dict[str, Any]:
        """バッチの生データを取る．済んでいるスライド・ファイルは取らない．GDC のバッチは，ファイルが揃っているかを見るだけ．

        取得に失敗したスライドは，``download.slide_passes`` 回まで，間（``download.pass_wait_s``）をあけて取り直す（ネットワークや取得元の
        障害で，その間に当たったスライドが全部 ``download_failed`` で除外されないように）．取り直して直るかもしれない失敗
        （通信の失敗・5xx など）が，取り直しの後もバッチの ``download.max_failed_frac`` を超えて残るなら，``downloaded`` の印を書かずに
        ``DownloadOutage`` で止める（直ったら再実行すると，このバッチの失敗した分から取り直す）．
        """
        assert self.progress is not None
        self.progress.set_download(b.index)
        if b.source == "gdc":
            return self._check_gdc_batch(b)
        fetches, n_have, no_files = self._prepare_fetches(b)
        failed: dict[str, fetch.SlideOutcome] = {}  # 最後の試行でも失敗したスライド
        for sid in no_files:
            o = fetch.SlideOutcome(sid, False, "IDC のインスタンスの一覧がない", retryable=False)
            self._on_download(b, o)
            failed[sid] = o
        self.layout.raw_batch(b.index).mkdir(parents=True, exist_ok=True)
        n_removed = fetch.clean_stale_parts(self.layout.raw_batch(b.index))
        if n_removed:
            _log.info("バッチ %d: 前回の途中のファイル %d 個を消した", b.index, n_removed)
        todo_bytes = sum(f.size or 0 for s in fetches for f in s.files if not (f.dest.is_file() and f.dest.stat().st_size == f.size))
        _log.info("バッチ %d: 取得 %d 枚（%s），済み %d 枚", b.index, len(fetches), human_bytes(todo_bytes), n_have)
        got = 0
        n_ok = 0
        dl_seconds = 0.0
        waited = 0.0
        passes = 0
        retried = 0
        while True:
            t_pass = time.monotonic()
            outcomes = self._download_pass(b, fetches)
            dl_seconds += time.monotonic() - t_pass
            got += sum(o.bytes for o in outcomes)
            n_ok += sum(o.ok for o in outcomes)
            for o in outcomes:
                if not o.ok:
                    failed[o.slide_id] = o
            retry = [sid for sid, o in failed.items() if o.retryable]
            if not retry or passes >= self.settings.dl_slide_passes:
                break
            wait_s = self.settings.dl_pass_waits[min(passes, len(self.settings.dl_pass_waits) - 1)]
            passes += 1
            retried += len(retry)
            _log.warning(
                "バッチ %d: 取得に失敗した %d 枚（通信の失敗など）を %s 待って取り直す（%d/%d 回目）．例: %s", b.index, len(retry),
                human_duration(wait_s), passes, self.settings.dl_slide_passes, failed[retry[0]].error,
            )
            t_wait = time.monotonic()
            self.stop.wait(wait_s)  # 中断されたら，すぐ戻る
            waited += time.monotonic() - t_wait
            self._check_stop()
            for sid in retry:
                failed.pop(sid)  # 取り直して，成功すれば消える．失敗すれば，次の結果で入れ直す
            fetches, _, _ = self._prepare_fetches(b, only=set(retry))
        retryable_left = [sid for sid, o in failed.items() if o.retryable]
        limit = max(1, int(self.settings.dl_max_failed_frac * len(b.slide_ids)))  # 小さなバッチでも 1 枚までは許す
        if len(retryable_left) > limit:
            raise workers.DownloadOutage(
                f"バッチ {b.index}: {len(retryable_left)}/{len(b.slide_ids)} 枚の取得が，{passes + 1} 回の試行のあとも通信の失敗などで終わらない"
                f"（許容 {limit} 枚．例: {failed[retryable_left[0]].error}）．ネットワークか取得元の障害の可能性がある．"
                "直ったら再実行する（このバッチの失敗した分から取り直す．済んだ分は取り直さない）"
            )
        for _ in failed:
            self.progress.slide_done(reason=DOWNLOAD_FAILED)  # 失敗は，取り直しを尽くした後の結果で 1 度だけ数える
        sec = dl_seconds
        summary = {
            "batch": b.index, "slides": len(b.slide_ids), "downloaded": n_ok, "failed": sorted(failed), "bytes": got,
            "seconds": round(sec, 4), "mb_per_s": round(got / max(sec, 1e-9) / 1e6, 1), "guard_wait_s": round(self.guard.waited_s, 1),
            "retry_passes": passes, "retried_slides": retried, "retry_wait_s": round(waited, 1),
        }
        write_mark(self.layout.batch_mark(b.index, "downloaded"), summary)
        self.progress.set_download(None)
        _log.info("バッチ %d: 取得を終えた（%s，%.1f MB/s，失敗 %d 枚，取り直し %d 回）", b.index, human_bytes(got), summary["mb_per_s"], len(failed), passes)
        return summary

    def _check_gdc_batch(self, b: Batch) -> dict[str, Any]:
        missing = []
        for sid in b.slide_ids:
            if slide_mark(self.layout, sid) is not None:
                continue
            row = self.slides.loc[sid]
            p = self.layout.gdc_slide(sid, row.file_name)
            if not (p.is_file() and p.stat().st_size == int(row.file_size)):
                missing.append(sid)
        if missing:
            _log.warning("バッチ %d（GDC）: SVS が %d 枚そろっていない．gdc-download を実行してから run をやり直す", b.index, len(missing))
            if self.progress:
                self.progress.set_download(None)
            return {"batch": b.index, "missing": missing}
        summary = {"batch": b.index, "slides": len(b.slide_ids), "downloaded": 0, "failed": [], "bytes": 0, "seconds": 0.0}
        write_mark(self.layout.batch_mark(b.index, "downloaded"), summary)
        return summary

    def _check_stop(self) -> None:
        """止める合図（``stop``）が立っていたら例外にする．取得のスレッドが失敗したせいなら，その失敗を原因にした ``RuntimeError``，
        そうでなければ中断（``KeyboardInterrupt``）．"""
        if not self.stop.is_set():
            return
        err = self.prefetch_error
        if err is not None and not isinstance(err, KeyboardInterrupt):
            raise RuntimeError(f"取得のスレッドが失敗したので止める: {type(err).__name__}: {err}") from err
        raise KeyboardInterrupt("中断")

    def _raw_batches_on_disk(self, excluding: int) -> int:
        raw = self.layout.raw
        if not raw.is_dir():
            return 0
        n = 0
        for p in raw.iterdir():
            if p.is_dir() and p.name.startswith("b") and p.name != batch_name(excluding):
                n += 1
        return n

    def _prefetch(self, todo: list[Batch], ready: dict[int, threading.Event]) -> None:
        """取得が要るバッチを順に取る（生データのバッチ数と空きの条件を満たす間だけ）．"""
        try:
            for b in todo:
                last_log = 0.0
                while not self.stop.is_set():
                    ok, why = fetch.may_start_batch(self._raw_batches_on_disk(b.index) if b.source == "idc" else 0, self.settings.max_raw_batches, self.guard)
                    if ok:
                        break
                    if time.monotonic() - last_log > 300:
                        _log.info("バッチ %d の取得を待つ: %s", b.index, why)
                        last_log = time.monotonic()
                    self.stop.wait(self.settings.guard_poll_s)
                if self.stop.is_set():
                    return
                self.download_batch(b)
                ready[b.index].set()
        except BaseException as e:  # noqa: BLE001
            if not isinstance(e, KeyboardInterrupt):  # 主のスレッドが止める合図を立てたことによる中断は，記録しない
                _log.exception("バッチの取得で失敗した．run を止める（直したら再実行すると続きから進む）")
                mark_logged(e)
            self.prefetch_error = e
            self.stop.set()
            for ev in ready.values():
                ev.set()

    # --- タイル化 -------------------------------------------------------------

    def _tmp_ok(self, b: Batch, sid: str, mark: dict[str, Any]) -> bool:
        if mark.get("status") != "tiled":
            return True
        d = self.layout.work_slide(b.index, sid)
        return (d / "tiles.parquet").is_file() and all((d / f"{code}.tar").is_file() for code, n in (mark.get("n_written") or {}).items() if n)

    def _make_job(self, b: Batch, sid: str) -> render.TileJob:
        row = self.slides.loc[sid]
        if b.source == "gdc":
            slide_path = self.layout.gdc_slide(sid, row.file_name)
        else:
            slide_path = find_slide_path(self.layout.raw_slide(b.index, sid)) or (self.layout.raw_slide(b.index, sid) / "missing.dcm")
        return render.TileJob(
            slide_id=sid,
            slide_barcode=str(row.slide_barcode),
            batch=b.index,
            slide_path=str(slide_path),
            width=int(row.width),
            height=int(row.height),
            mpp0=float(row.mpp),
            mask_path=str(self.ws.masks_dir / str(row.mask_file)),
            mask_mpp=float(row.mask_mpp),
            mask_size=(int(row.mask_width), int(row.mask_height)),
            selected_path=str(plan.selected_path(self.ws, sid)),
            out_dir=str(self.layout.work_slide(b.index, sid)),
            state_path=str(self.layout.slide_state(sid)),
            qc_thumb=str(self.layout.qc_thumb(sid)),
            qc_classes=str(self.layout.qc_classes(sid)),
            misaligned_png=str(self.layout.misaligned_dir() / f"{row.slide_barcode}_{sid[:8]}.png"),
            tile=self.settings.tile,
            align=self.settings.align,
            codes=self.settings.codes,
        )

    def _record_result(self, job: render.TileJob, res: dict[str, Any]) -> None:
        if res["status"] == "tiled":
            _log.debug("%s: タイル %d 枚（%.1f 秒，IoU %.3f）", job.slide_barcode, res["n_tiles"], res["seconds"].get("total", 0), res["align"]["iou"])
            a = res["align"]
            if a.get("rule") in (RULE_PRECISION, RULE_RECALL):  # IoU 以外の規則で通したスライドは記録に残す
                _log.info("位置合わせ %s（%s の規則で通した）: IoU %.3f，precision %.3f，recall %.3f，マスクの非背景 %.3f",
                          job.slide_barcode, a["rule"], a["iou"], a["precision"], a["recall"], a["mask_frac"])
            reason = ""
        else:
            reason = res["reason"]
            _log.warning("除外 %s（%s）: %s", job.slide_barcode, reason, res["error"])
        assert self.progress is not None
        self._reported.add(job.slide_id)
        self.progress.slide_done(n_tiles=res.get("n_tiles", 0), tile_seconds=res["seconds"].get("tile") or 0.0, reason=reason)

    def _record_crash(self, job: render.TileJob, error: str, reason: str = render.TILE_CRASHED) -> None:
        res = {"slide_id": job.slide_id, "slide_barcode": job.slide_barcode, "batch": job.batch, "status": "excluded", "reason": reason,
               "error": error, "n_tiles": 0, "n_planned": {}, "n_written": {}, "n_failed": {}, "seconds": {}}
        write_mark(job.state_path, res)
        shutil.rmtree(job.out_dir, ignore_errors=True)
        self._record_result(job, res)

    def _heartbeat(self, running: list[tuple[render.TileJob, float]]) -> None:
        """タイル化が長く進まないとき，実行中のスライドと経過時間を記録し，``progress.json`` も更新する（止まったワーカーに気づけるように）．"""
        running = sorted(running, key=lambda x: -x[1])
        detail = "，".join(f"{j.slide_barcode}（{human_duration(age)}）" for j, age in running[:10])
        _log.warning("タイル化が %s 以上 1 枚も終わっていない．実行中 %d 枚（長い順）: %s", human_duration(workers.HEARTBEAT_S), len(running), detail or "-")
        if self.progress:
            self.progress.write(force=True)

    def _settle(self, jobs: Sequence[render.TileJob]) -> list[render.TileJob]:
        """ワーカーが印を書いたのに結果が届かなかったスライド（落ちる直前に終わったもの）を進捗に数え，印のないスライドを返す．"""
        todo: list[render.TileJob] = []
        for j in jobs:
            m = slide_mark(self.layout, j.slide_id)
            if m is None:
                todo.append(j)
            elif j.slide_id not in self._reported:
                self._record_result(j, m)
        return todo

    def _isolate(self, jobs: Sequence[render.TileJob], on_error: Callable[[Any, BaseException], None]) -> None:
        """スライドを 1 枚ずつ別のプールで処理する（落とすスライドを見つけて ``tile_crashed``，時間を超えるものを ``tile_timeout`` で除外する）．"""
        for job in jobs:
            if slide_mark(self.layout, job.slide_id) is not None:
                continue
            try:
                workers.run_jobs(
                    render.tile_slide, [job], 1, self._record_result, on_error, force_pool=True, lock_path=self.layout.workers_lock,
                    heartbeat_s=workers.HEARTBEAT_S, on_heartbeat=self._heartbeat, job_timeout_s=self.settings.job_timeout_s,
                )
            except workers.JobTimeout:
                self._record_crash(job, f"{self.settings.job_timeout_s:.0f} 秒たっても終わらなかった（ワーカーが止まった可能性）", render.TILE_TIMEOUT)
            except BrokenProcessPool:
                self._record_crash(job, "ワーカーが異常終了した（OpenSlide・デコーダの異常，メモリ不足など）")

    def _run_tile_jobs(self, jobs: list[render.TileJob]) -> None:
        """タイル化の仕事を並列に流す．ワーカーが落ちたら，残りを新しいプールでやり直す．

        ``pool_retries`` 回やり直しても落ちるなら，落ちたときに実行中だった可能性のあるスライドだけを 1 枚ずつ別のプールで試し
        （落とすものは ``tile_crashed``），残りはやり直しの回数を数え直して普通に（並列で）進める．
        ``tiling.job_timeout_s`` を超えて終わらないスライドは，プールを止めて ``tile_timeout`` で除外する．
        """

        def on_error(job: render.TileJob, e: BaseException) -> None:
            _log.error("タイル化で想定外のエラー（印は付けない．再実行でやり直す）: %s: %s: %s", job.slide_barcode, type(e).__name__, e)

        self._reported = set()
        remaining = list(jobs)
        breaks = 0
        while remaining:
            try:
                workers.run_jobs(
                    render.tile_slide, remaining, self.workers, self._record_result, on_error, lock_path=self.layout.workers_lock,
                    heartbeat_s=workers.HEARTBEAT_S, on_heartbeat=self._heartbeat, job_timeout_s=self.settings.job_timeout_s,
                )
                return
            except workers.JobTimeout as e:
                for job in e.timed_out:
                    self._record_crash(job, f"{self.settings.job_timeout_s:.0f} 秒たっても終わらなかった（ワーカーが止まった可能性）", render.TILE_TIMEOUT)
                remaining = self._settle(remaining)
                _log.error("タイル化が時間（%.0f 秒）を超えたスライド %d 枚を除外した．残り %d 枚をやり直す", self.settings.job_timeout_s, len(e.timed_out), len(remaining))
            except BrokenProcessPool as e:
                remaining = self._settle(remaining)
                breaks += 1
                _log.error("タイル化のワーカーが落ちた（残り %d 枚．%d/%d 回目）", len(remaining), breaks, self.settings.pool_retries + 1)
                if remaining and breaks > self.settings.pool_retries:
                    suspects = [j for j in getattr(e, "suspects", ()) if slide_mark(self.layout, j.slide_id) is None] or remaining
                    _log.error("落とすスライドを見つけるため，疑わしい %d 枚を 1 枚ずつ分けて試す", len(suspects))
                    self._isolate(suspects, on_error)
                    remaining = self._settle(remaining)
                    breaks = 0

    def tile_batch(self, b: Batch) -> dict[str, Any]:
        t0 = time.monotonic()
        assert self.progress is not None
        self.progress.set_stage("tile", b.index)
        jobs: list[render.TileJob] = []
        for sid in b.slide_ids:
            mark = slide_mark(self.layout, sid)
            if mark is not None:
                if self._tmp_ok(b, sid, mark):
                    continue
                _log.warning("%s: タイル化の一時出力がないので，印を消してタイル化し直す", self.slides.loc[sid, "slide_barcode"])
                self.layout.slide_state(sid).unlink(missing_ok=True)  # 印が残っていると，ワーカーが落ちた後の「残り」から外れてしまう
            jobs.append(self._make_job(b, sid))
        # 重い（取得量の多い）スライドを先に
        weight = {sid: int(self.slides.loc[sid, "download_bytes"]) for sid in b.slide_ids}
        jobs.sort(key=lambda j: (-weight[j.slide_id], j.slide_id))
        _log.info("バッチ %d: タイル化 %d 枚（済み %d 枚），プロセス %d", b.index, len(jobs), len(b.slide_ids) - len(jobs), self.workers)
        self._run_tile_jobs(jobs)
        self._check_stop()
        unfinished = [sid for sid in b.slide_ids if slide_mark(self.layout, sid) is None]
        if unfinished:
            raise RuntimeError(f"バッチ {b.index}: {len(unfinished)} 枚のタイル化が完了しなかった（例 {unfinished[0]}）．ログを見て，直したら再実行する")
        marks = [slide_mark(self.layout, sid) for sid in b.slide_ids]
        n_tiled = sum(m["status"] == "tiled" for m in marks)
        reasons = Counter(m["reason"] for m in marks if m["status"] == "excluded")
        n_tiles = sum(m.get("n_tiles", 0) for m in marks)
        sec = time.monotonic() - t0
        summary = {"batch": b.index, "slides": len(b.slide_ids), "tiled": n_tiled, "excluded": dict(reasons), "tiles": n_tiles, "seconds": round(sec, 3),
                   "tiles_per_s": round(n_tiles / max(sec, 1e-9), 1), **self._recipe_fields()}
        write_mark(self.layout.batch_mark(b.index, "tiled"), summary)
        _log.info("バッチ %d: タイル化を終えた（タイル %d 枚，%s，除外 %s）", b.index, n_tiles, human_duration(sec), dict(reasons) or "なし")
        return summary

    def _recipe_fields(self) -> dict[str, Any]:
        """バッチの印に残す，このときのタイル化・位置合わせの設定と，ライブラリの版．"""
        return {"recipe_sha256": self.recipe_sha256, "recipe": self.recipe, "versions": self.versions}

    # --- シャード ------------------------------------------------------------

    def merge_batch(self, b: Batch) -> dict[str, Any]:
        t0 = time.monotonic()
        assert self.progress is not None
        self.progress.set_stage("shard", b.index)
        sources, expected, missing = [], 0, []
        for sid in b.slide_ids:
            mark = slide_mark(self.layout, sid)
            if mark is None or mark["status"] != "tiled" or not mark.get("n_tiles"):
                continue
            if not self._tmp_ok(b, sid, mark):
                missing.append(sid)
                continue
            row = self.slides.loc[sid]
            sources.append(writer.SlideSource(sid, str(row.slide_barcode), str(row.patient_id), str(row.project), str(row.split), self.layout.work_slide(b.index, sid)))
            expected += int(mark["n_tiles"])
        if missing:
            raise RuntimeError(
                f"バッチ {b.index}: タイル化の一時出力（{self.layout.work_batch(b.index)}）が消えているスライドが {len(missing)} 枚ある"
                f"（{', '.join(missing[:3])}{' ほか' if len(missing) > 3 else ''}）．再実行すると，これらをタイル化からやり直す"
            )
        results = writer.merge_batch(
            self.layout, b.index, sources, [c for c, _ in self.settings.codes], target_bytes=self.settings.shard_target_bytes,
            salt=self.settings.shuffle_salt, tile_size=self.settings.tile.size,
        )
        written = sum(r.n_tiles for r in results)
        if written != expected:
            raise RuntimeError(f"バッチ {b.index}: シャードに書いたタイル {written} 枚が，タイル化の結果 {expected} 枚と合わない")
        sec = time.monotonic() - t0
        summary = {"batch": b.index, "tiles": written, "groups": [r.to_json() for r in results], "seconds": round(sec, 3), **self._recipe_fields()}
        write_mark(self.layout.batch_mark(b.index, "sharded"), summary)
        _log.info("バッチ %d: シャードを書いた（タイル %d 枚，シャード %d 個，%s）", b.index, written, sum(len(r.shards) for r in results), human_duration(sec))
        return summary

    # --- 後始末 --------------------------------------------------------------

    def cleanup_batch(self, b: Batch) -> dict[str, Any]:
        assert self.progress is not None
        self.progress.set_stage("cleanup", b.index)
        freed = 0
        if b.source == "gdc":
            for sid in b.slide_ids:
                d = self.layout.gdc / sid
                freed += _dir_size(d)
                shutil.rmtree(d, ignore_errors=True)
        else:
            freed = _dir_size(self.layout.raw_batch(b.index))
            shutil.rmtree(self.layout.raw_batch(b.index), ignore_errors=True)
        shutil.rmtree(self.layout.work_batch(b.index), ignore_errors=True)  # 一時出力も消してから TRIM する（そのブロックも対象にする）
        trim = workers.run_trim(self.settings.fstrim_argv, self.settings.fstrim_timeout_s)
        summary = {"batch": b.index, "freed_bytes": freed, "trim": trim}
        write_mark(self.layout.batch_mark(b.index, "done"), summary)
        _log.info("バッチ %d: 後始末を終えた（生データ %s を消した）", b.index, human_bytes(freed))
        return summary

    # --- 全体 ----------------------------------------------------------------

    def n_processed(self) -> int:
        """タイル化か除外が決まっているスライドの数（取得の失敗は，そのバッチの取得をやり直すとき取り直すので，まだ数えない）．"""
        batch_of = {sid: b.index for b in self.batches for sid in b.slide_ids}
        n = 0
        for sid in self.slides.index:
            m = slide_mark(self.layout, sid)
            if m is None:
                continue
            if m["status"] == "excluded" and m.get("reason") == DOWNLOAD_FAILED and not stage_done(self.layout, batch_of.get(sid, -1), "downloaded"):
                continue
            n += 1
        return n

    def _drop_stale_tiled(self, todo: list[Batch]) -> None:
        """タイル化の済んだ（印のある）バッチで，スライドの一時出力が消えているものは，そのスライドの印とバッチの ``tiled`` の印を消す．

        ``tiled`` の印があると，シャードを書く段階が消えた一時出力を読んで，再実行のたびに失敗して止まる．印を消せば，普通の流れで
        タイル化からやり直す（生データが消えていれば，取得からやり直す）．
        """
        for b in todo:
            if not stage_done(self.layout, b.index, "tiled") or stage_done(self.layout, b.index, "sharded"):
                continue
            stale = []
            for sid in b.slide_ids:
                m = slide_mark(self.layout, sid)
                if m is not None and not self._tmp_ok(b, sid, m):
                    stale.append(sid)
            if not stale:
                continue
            for sid in stale:
                self.layout.slide_state(sid).unlink(missing_ok=True)
            self.layout.batch_mark(b.index, "tiled").unlink(missing_ok=True)
            _log.warning(
                "バッチ %d: タイル化の一時出力（%s）が消えているスライドが %d 枚ある（例 %s）．印を消して，タイル化からやり直す",
                b.index, self.layout.work_batch(b.index), len(stale), self.slides.loc[stale[0], "slide_barcode"],
            )

    def run(self) -> int:
        layout = self.layout
        workers.wait_for_stragglers(layout.workers_lock)  # 前回のワーカーが残っていれば，終わるまで待つ（同じ一時出力を取り合わない）
        todo = [b for b in self.batches if not stage_done(layout, b.index, "done")]
        if self.opts.max_batches:
            todo = todo[: self.opts.max_batches]
        self._drop_stale_tiled(todo)
        total_slides = len(self.slides)
        total_bytes = int(self.slides["download_bytes"].sum())
        prior = 0
        for sid in self.slides.index:
            if slide_mark(layout, sid) is not None or read_json(layout.download_state(sid)) is not None:
                prior += int(self.slides.loc[sid, "download_bytes"])
        self.progress = RunProgress(
            layout.logs / "progress.json", mode="pilot" if layout.pilot else "full", total_slides=total_slides, start_done=self.n_processed(),
            total_bytes=total_bytes, prior_bytes=prior, n_batches=len(self.batches), batches_done=len(self.batches) - len([b for b in self.batches if not stage_done(layout, b.index, "done")]),
            milestones=self.settings.milestones,
        )
        _log.info("タイル化・位置合わせの設定（sha256 %s）: %s．ライブラリ: %s", self.recipe_sha256[:12], json.dumps(self.recipe, ensure_ascii=False, sort_keys=True), self.versions)
        _log.info(
            "run を始める（%s）: スライド %d 枚，バッチ %d 個（未完了 %d 個，今回 %d 個），取得量 %s",
            "試運転" if layout.pilot else "本番", total_slides, len(self.batches), len([b for b in self.batches if not stage_done(layout, b.index, "done")]),
            len(todo), human_bytes(total_bytes),
        )
        ready = {b.index: threading.Event() for b in todo}
        need_dl = []
        for b in todo:
            if stage_done(layout, b.index, "downloaded") and (stage_done(layout, b.index, "tiled") or self.raw_ok(b)):
                ready[b.index].set()
            else:
                layout.batch_mark(b.index, "downloaded").unlink(missing_ok=True)
                need_dl.append(b)
        # 先読み: 取得が要るバッチを順に．
        # 前回の途中のファイルは，どのバッチの取得も始まる前に（ここで）片付ける
        fetch.clean_stale_parts(layout.raw)
        pf = threading.Thread(target=self._prefetch, args=(need_dl, ready), name="prefetch", daemon=True)
        pf.start()
        try:
            for b in todo:
                while not ready[b.index].wait(1.0):
                    if self.prefetch_error is not None:
                        break
                if self.prefetch_error is not None:
                    raise self.prefetch_error
                if not stage_done(layout, b.index, "downloaded"):
                    self.blocked.append(b.index)
                    continue
                if not stage_done(layout, b.index, "tiled"):
                    self.tile_batch(b)
                if not stage_done(layout, b.index, "sharded"):
                    self.merge_batch(b)
                self.cleanup_batch(b)
                self.progress.batch_finished()
                self._write_slides_table()
        except BaseException:
            self.stop.set()
            raise
        finally:
            self.stop.set()
            pf.join(timeout=60)
        self._write_slides_table()
        snap = self.progress.finish()
        if self.blocked:
            _log.warning("GDC から取るスライドのバッチ %s は処理していない（gdc-download を実行してから run をやり直す）", self.blocked)
            return 3
        _log.info("run を終えた: %s", snap["slides"])
        retryable = self.retryable_exclusions()
        if retryable:
            _log.warning(
                "取り直せるかもしれない除外が残っている: %s．原因（ネットワーク，ディスク，読み出しの異常など）を直したら，新しいバッチにして取り直す:\n  %s",
                retryable, self.opts.retry_hint or "python -m pathssl.data run --retry-failed",
            )
            return 4
        return 0

    def retryable_exclusions(self) -> dict[str, int]:
        """取り直せば直るかもしれない理由（``RETRYABLE_REASONS``）で除外されているスライドの数（理由ごと）．"""
        counts: Counter[str] = Counter()
        for sid in self.slides.index:
            m = slide_mark(self.layout, sid)
            if m is not None and m["status"] == "excluded" and m.get("reason") in RETRYABLE_REASONS:
                counts[m["reason"]] += 1
        return dict(sorted(counts.items()))

    def _write_slides_table(self) -> None:
        df = build_slides_table(self.table_base, self.layout, self.batches, [c for c, _ in self.settings.codes], redact=redaction_pairs(self.ws, self.layout))
        atomic_write_parquet(df, self.layout.slides_parquet)


def _dir_size(path: Path) -> int:
    total = 0
    if path.is_dir():
        for p in path.rglob("*"):
            try:
                if p.is_file():
                    total += p.stat().st_size
            except OSError:
                pass
    return total


def run_pipeline(
    ws,
    layout: RunLayout,
    slides: pd.DataFrame,
    instances: pd.DataFrame,
    table_base: pd.DataFrame,
    no_plan: list[str],
    settings: RunSettings,
    opts: RunOptions,
) -> int:
    """バッチの計画を作って（読んで），``Pipeline`` を実行する．``opts.dry_run`` なら計画を表示するだけ（何も書かず，ロックも取らない）．終了コードを返す．"""
    plan_sig = plan_signature(ws.plan / "caps.json")
    if opts.dry_run:  # 表示だけ．何も書かず，ロックも取らない
        batches = load_or_create_batch_plan(layout, slides, settings, plan_sig=plan_sig, write=False, allow_recipe_change=opts.allow_recipe_change)
        print_plan(batches, layout)
        return 0
    with workers.RunLock(layout.lock_file):
        # 計画の作成・設定の記録（書き込み）も，ロックを取ってから．別の run が動いている間は，計画に触れない
        batches = load_or_create_batch_plan(layout, slides, settings, plan_sig=plan_sig, allow_recipe_change=opts.allow_recipe_change)
        if opts.retry_failed:
            batches, moved = add_retry_batches(layout, batches, slides, settings, opts.retry_reasons)
            _log.info("取り直すスライド %d 枚を新しいバッチに移した", len(moved))
        for sid in no_plan:  # plan の選択がないので除外する（印を付けて，表に理由を残す）
            if not slide_mark(layout, sid):
                write_mark(layout.slide_state(sid), {"slide_id": sid, "status": "excluded", "reason": render.NO_PLAN, "error": "plan の選択（selected）がない",
                                                     "n_tiles": 0, "n_planned": {}, "n_written": {}, "n_failed": {}, "seconds": {}})
        return Pipeline(ws, layout, slides, instances, settings, opts, batches, table_base).run()
