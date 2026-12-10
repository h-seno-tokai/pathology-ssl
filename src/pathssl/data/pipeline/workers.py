"""プロセスプール（spawn）で仕事を流す ``run_jobs`` と，ワーカーの後始末（親が死んだら死ぬ・共有ロック）・排他ロック・TRIM・シグナルの扱い．"""

from __future__ import annotations

import contextlib
import ctypes
import fcntl
import multiprocessing
import os
import shlex
import signal
import subprocess
import threading
import time
from collections.abc import Callable, Iterator, Sequence
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from concurrent.futures.process import BrokenProcessPool
from pathlib import Path
from typing import Any

from pathssl.data.core.log import get_logger
from pathssl.data.core.progress import human_duration

_log = get_logger("run")


def run_trim(cmd: str | Sequence[str], timeout_s: float = 3600.0) -> dict[str, Any]:
    """設定の TRIM コマンド（文字列か，分けた引数）を実行して結果を返す（失敗しても例外にしない．解釈できない文字列も失敗として返す）．空なら実行しない．"""
    if isinstance(cmd, str):
        if not cmd.strip():
            return {"ran": False}
        try:
            argv = shlex.split(cmd)
        except ValueError as e:
            _log.warning("TRIM に失敗した（続ける）: コマンドを解釈できない: %s", e)
            return {"ran": True, "returncode": None, "output": f"{type(e).__name__}: {e}", "seconds": 0.0}
    else:
        argv = list(cmd)
        if not argv:
            return {"ran": False}
    t0 = time.monotonic()
    try:
        proc = subprocess.run(argv, capture_output=True, text=True, timeout=timeout_s, check=False)
        out = {"ran": True, "returncode": proc.returncode, "output": (proc.stdout + proc.stderr).strip()[-500:]}
    except (OSError, subprocess.SubprocessError) as e:
        out = {"ran": True, "returncode": None, "output": f"{type(e).__name__}: {e}"}
    out["seconds"] = round(time.monotonic() - t0, 1)
    if out["returncode"] == 0:
        _log.info("TRIM: %s（%s）", out["output"] or "ok", human_duration(out["seconds"]))
    else:
        _log.warning("TRIM に失敗した（続ける）: 終了コード %s: %s", out["returncode"], out["output"])
    return out


class DownloadOutage(RuntimeError):
    """バッチの取得が，取り直しの後も通信の失敗などで終わらなかった（ネットワークや取得元の障害の可能性）．"""


class RunLock:
    """``state/run.lock`` の排他ロック（同じ出力先に ``run`` を二重に走らせない）．"""

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self._fd: int | None = None

    def __enter__(self) -> RunLock:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._fd = os.open(self.path, os.O_CREAT | os.O_RDWR, 0o644)
        try:
            fcntl.flock(self._fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            os.close(self._fd)
            self._fd = None
            raise SystemExit(f"同じ出力先で別の run が動いている（{self.path}）") from None
        os.ftruncate(self._fd, 0)
        os.write(self._fd, f"{os.getpid()}\n".encode())
        return self

    def __exit__(self, *exc) -> None:
        if self._fd is not None:
            os.close(self._fd)
            self._fd = None


# --------------------------------------------------------------------------- プロセスプール


STRAGGLER_WAIT_S = 600.0  # 前回の run のワーカーが残っているとき，終わるのを待つ最大の秒数

_worker_lock_fd: int | None = None  # ワーカーが持つロックの fd（プロセスの終わりまで開けておく）


def _worker_init(parent_pid: int, lock_path: str | None = None) -> None:
    """プールのワーカーの初期化（子プロセスで 1 度）．親（run 本体）が死んだら，このプロセスも SIGKILL で死ぬようにする．

    Linux の ``PR_SET_PDEATHSIG``．``kill`` や OOM キラーで本体が死んでも，ワーカーが孤児として残りの仕事を続けて，
    再起動した run と同じ一時出力を取り合うことがなくなる．この信号は，ワーカーを作ったスレッド（``submit`` を呼ぶ本体のスレッド）が
    終わったときに送られる．``prctl`` を呼ぶ前に親が死んでいたら，すぐ終わる．
    ``lock_path`` があれば，その共有ロックをワーカーが生きている間持つ（再起動した run が ``wait_for_stragglers`` で残りを待てる）．
    """
    global _worker_lock_fd
    try:
        ctypes.CDLL("libc.so.6", use_errno=True).prctl(1, int(signal.SIGKILL), 0, 0, 0)  # PR_SET_PDEATHSIG
    except (OSError, AttributeError):
        pass  # Linux 以外
    if os.getppid() != parent_pid:
        os._exit(1)
    if lock_path:
        try:
            _worker_lock_fd = os.open(lock_path, os.O_CREAT | os.O_RDWR, 0o644)
            fcntl.flock(_worker_lock_fd, fcntl.LOCK_SH)
        except OSError:
            pass


def wait_for_stragglers(lock_path: str | os.PathLike, timeout_s: float | None = None) -> bool:
    """前回の run のワーカー（共有ロックを持つ）が全員終わるまで待つ．待ったなら True．``timeout_s`` を超えたら ``RuntimeError``．"""
    timeout_s = STRAGGLER_WAIT_S if timeout_s is None else timeout_s
    path = Path(lock_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(path, os.O_CREAT | os.O_RDWR, 0o644)
    waited = False
    t0 = time.monotonic()
    try:
        while True:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                return waited
            except BlockingIOError:
                pass
            if not waited:
                waited = True
                _log.warning("前回の run のワーカーがまだ動いている．終わるまで待つ（最大 %s）", human_duration(timeout_s))
            if time.monotonic() - t0 > timeout_s:
                raise RuntimeError(f"前回の run のワーカーが {human_duration(timeout_s)} たっても終わらない．ps で pathssl のプロセスを確かめて止める（{path}）")
            time.sleep(min(1.0, max(timeout_s / 20, 0.01)))
    finally:
        os.close(fd)  # ロックも手放す


POOL_POLL_S = 60.0  # 完了を待つ 1 回の最長の秒数．完了がなくても，この間隔で時間切れと停滞を見る
HEARTBEAT_S = 600.0  # 仕事が 1 つも終わらないまま，これだけ経ったら，実行中の仕事を記録する


class JobTimeout(BrokenProcessPool):
    """仕事が時間（``job_timeout_s``）を超えて終わらなかったので，プールを止めた．

    ``timed_out`` は超えた仕事，``in_flight`` はそのとき未完了だった仕事（投入順），``suspects`` はそのうち実行中だった可能性のあるもの．
    """

    timed_out: list[Any]
    in_flight: list[Any]
    suspects: list[Any]


def run_jobs(
    fn: Callable[[Any], Any],
    jobs: Sequence[Any],
    workers: int,
    on_result: Callable[[Any, Any], None],
    on_error: Callable[[Any, BaseException], None],
    *,
    window: int | None = None,
    force_pool: bool = False,
    lock_path: str | os.PathLike | None = None,
    poll_s: float | None = None,
    heartbeat_s: float | None = None,
    on_heartbeat: Callable[[list[tuple[Any, float]]], None] | None = None,
    job_timeout_s: float | None = None,
) -> None:
    """``fn(job)`` を ``workers`` プロセス（spawn）で実行し，結果が出るたび ``on_result(job, result)`` を呼ぶ．

    投入は ``window``（既定は ``workers`` の 2 倍）件までの窓で行う（中断したとき，残りを走らせ続けない）．
    ``workers <= 1`` は同じプロセスで順に（``force_pool`` なら 1 プロセスのプールで）．``fn`` が例外を返したら ``on_error``．
    中断（KeyboardInterrupt など）では，投入済みの仕事を取り消し，ワーカーを止める．本体が突然死んだときも，ワーカーは
    本体と一緒に死ぬ（``_worker_init``）．``lock_path`` はワーカーが共有ロックを持つファイル（``wait_for_stragglers`` が待つ）．
    プールは，呼び出したスレッドが生きている間だけワーカーを生かすので，本体のスレッドから呼ぶこと．

    ワーカーが落ちたら ``BrokenProcessPool`` を送出する．そのとき，落ちる前に終わっていた仕事には先に ``on_result`` を呼ぶ．
    例外には ``in_flight``（未完了だった仕事，投入順）と ``suspects``（そのうち，落ちたときに実行中だった可能性のあるもの．
    ワーカーへの呼び出し口のキューは ``workers + 1`` 件なので，投入順の先頭からその件数）を付ける．

    ``poll_s`` ごとに状況を見て，仕事が 1 つも終わらないまま ``heartbeat_s`` たったら ``on_heartbeat([(仕事，実行を見てからの秒数), ...])``
    を呼ぶ．``job_timeout_s`` を超えて実行中の仕事があれば，プールを止めて ``JobTimeout`` を送出する（止まったワーカーで全体が止まらないように）．
    """
    if not jobs:
        return
    if workers <= 1 and not force_pool:
        for job in jobs:
            try:
                res = fn(job)
            except Exception as e:  # noqa: BLE001
                on_error(job, e)
                continue
            on_result(job, res)
        return
    workers = max(workers, 1)
    window = max(window or 2 * workers, workers)
    poll_s = POOL_POLL_S if poll_s is None else poll_s
    heartbeat_s = HEARTBEAT_S if heartbeat_s is None else heartbeat_s
    ex = ProcessPoolExecutor(
        max_workers=workers, mp_context=multiprocessing.get_context("spawn"), initializer=_worker_init,
        initargs=(os.getpid(), None if lock_path is None else os.fspath(lock_path)),
    )
    pending: dict[Any, Any] = {}  # Future -> 仕事（投入順）
    started: dict[Any, float] = {}  # Future -> 実行中になったのを見た時刻
    last_done = time.monotonic()

    def deliver(fu, job) -> BrokenProcessPool | None:
        try:
            res = fu.result()
        except BrokenProcessPool as e:
            return e
        except Exception as e:  # noqa: BLE001
            on_error(job, e)
            return None
        on_result(job, res)
        return None

    try:
        it = iter(jobs)
        exhausted = False
        while True:
            while not exhausted and len(pending) < window:
                try:
                    job = next(it)
                except StopIteration:
                    exhausted = True
                    break
                pending[ex.submit(fn, job)] = job
            if not pending:
                break
            snapshot = list(pending.items())
            done, _ = wait(list(pending), timeout=poll_s, return_when=FIRST_COMPLETED)
            now = time.monotonic()
            delivered: set = set()
            broken: BrokenProcessPool | None = None
            for fu in done:
                job = pending.pop(fu)
                started.pop(fu, None)
                err = deliver(fu, job)
                if err is None:
                    delivered.add(fu)
                else:
                    broken = broken or err
            if broken is not None:
                for fu, job in list(pending.items()):  # ``done`` には入らなかったが，落ちる前に終わっていたもの
                    if fu.done():
                        pending.pop(fu)
                        started.pop(fu, None)
                        if deliver(fu, job) is None:
                            delivered.add(fu)
                unfinished = [job for fu, job in snapshot if fu not in delivered]
                broken.in_flight = unfinished  # type: ignore[attr-defined]
                broken.suspects = unfinished[: workers + 1]  # type: ignore[attr-defined]
                raise broken
            if done:
                last_done = now
            for fu in pending:
                if fu not in started and fu.running():
                    started[fu] = now
            if job_timeout_s:
                late = [job for fu, job in pending.items() if fu in started and now - started[fu] > job_timeout_s]
                if late:
                    exc = JobTimeout(f"{len(late)} 件の仕事が {job_timeout_s:.0f} 秒たっても終わらない")
                    exc.timed_out = late
                    exc.in_flight = list(pending.values())
                    exc.suspects = exc.in_flight[: workers + 1]
                    raise exc
            if not done and on_heartbeat is not None and now - last_done >= heartbeat_s:
                on_heartbeat([(job, now - started.get(fu, now)) for fu, job in pending.items() if fu.running()])
                last_done = now
    except BaseException:
        procs = list((getattr(ex, "_processes", None) or {}).values())  # shutdown の後は取れなくなる
        ex.shutdown(wait=False, cancel_futures=True)
        for proc in procs:
            try:
                proc.terminate()
            except Exception:  # noqa: BLE001
                pass
        raise
    else:
        ex.shutdown(wait=True)


@contextlib.contextmanager
def interrupt_on_signals() -> Iterator[None]:
    """SIGTERM・SIGHUP を ``KeyboardInterrupt`` にする（Ctrl-C と同じく，プールのワーカーと先読みのスレッドを止めて終わる）．

    ``kill <pid>`` や端末が閉じたときに，ワーカーが孤児として残らないようにする．メインのスレッドでだけ入れ，抜けたら元に戻す．
    無視する設定（``nohup`` が SIGHUP に付ける ``SIG_IGN``）になっている信号には，ハンドラを入れない（端末を閉じても動き続けるまま）．
    """
    if threading.current_thread() is not threading.main_thread():
        yield
        return

    def handler(signum, frame):  # noqa: ARG001
        raise KeyboardInterrupt(signal.Signals(signum).name)

    previous: dict[int, object] = {}
    for sig in (signal.SIGTERM, signal.SIGHUP):
        if signal.getsignal(sig) == signal.SIG_IGN:
            continue
        previous[sig] = signal.signal(sig, handler)
    try:
        yield
    finally:
        for sig, old in previous.items():
            signal.signal(sig, old)
