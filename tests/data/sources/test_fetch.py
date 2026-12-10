import hashlib
import os
import threading

import pytest

from pathssl.data.sources import fetch
from pathssl.data.sources.fetch import (
    BatchDownloader,
    DiskGuard,
    DownloadError,
    Fetch,
    SlideFetch,
    clean_stale_parts,
    gdc_download_file,
    may_start_batch,
    part_path,
    stream_download,
)
from tests.data.support.gcs_server import GcsLikeServer
from tests.data.support.rangeserver import RangeServer


def no_sleep(_):
    pass


BODY = os.urandom(300_000)


def test_stream_download_checks_the_goog_md5_and_replaces_atomically(tmp_path):
    with GcsLikeServer({"/a.dcm": BODY}) as srv:
        dest = tmp_path / "x" / "a.dcm"
        res = stream_download(srv.url("/a.dcm"), dest, size=len(BODY), chunk=64 * 1024)
    assert dest.read_bytes() == BODY
    assert res.bytes == len(BODY) and res.md5_hex == hashlib.md5(BODY).hexdigest() and res.attempts == 1 and not res.skipped
    assert not part_path(dest).exists()


def test_a_wrong_md5_is_retried_and_finally_fails_without_leaving_files(tmp_path):
    with GcsLikeServer({"/a.dcm": BODY}, bad_hash={"/a.dcm"}) as srv:
        dest = tmp_path / "a.dcm"
        with pytest.raises(DownloadError, match="md5") as e:
            stream_download(srv.url("/a.dcm"), dest, tries=3, sleep=no_sleep, base_wait=0)
        assert srv.n("/a.dcm") == 3
    assert not dest.exists() and not part_path(dest).exists()
    assert e.value.retryable is False  # 試行を尽くしても合わない = 取得元と索引の食い違い．後で取り直しても直らない


def test_md5_from_the_caller_wins_over_the_header(tmp_path):
    with GcsLikeServer({"/a.dcm": BODY}, bad_hash={"/a.dcm"}) as srv:
        res = stream_download(srv.url("/a.dcm"), tmp_path / "a.dcm", md5_hex=hashlib.md5(BODY).hexdigest())
    assert res.bytes == len(BODY)


def test_without_any_md5_only_the_size_is_checked(tmp_path):
    with GcsLikeServer({"/a.dcm": BODY}, omit_hash={"/a.dcm"}) as srv:
        stream_download(srv.url("/a.dcm"), tmp_path / "a.dcm", size=len(BODY))
        with pytest.raises(DownloadError, match="大きさ") as e:
            stream_download(srv.url("/a.dcm"), tmp_path / "b.dcm", size=len(BODY) + 1, tries=2, sleep=no_sleep)
        assert e.value.retryable is False


def test_transient_errors_are_retried_with_backoff(tmp_path):
    waits = []
    with GcsLikeServer({"/a.dcm": BODY}) as srv:
        srv.fail["/a.dcm"] = 2
        res = stream_download(srv.url("/a.dcm"), tmp_path / "a.dcm", sleep=waits.append, base_wait=2.0)
        assert srv.n("/a.dcm") == 3
    assert res.attempts == 3 and waits == [2.0, 4.0]


def test_a_missing_object_is_not_retried(tmp_path):
    with GcsLikeServer({}) as srv:
        with pytest.raises(DownloadError, match="404") as e:
            stream_download(srv.url("/none.dcm"), tmp_path / "n.dcm", tries=5, sleep=no_sleep)
        assert srv.n("/none.dcm") == 1
    assert e.value.retryable is False


def test_a_truncated_response_is_detected_and_retried(tmp_path):
    with GcsLikeServer({"/a.dcm": BODY}, short={"/a.dcm"}) as srv:
        with pytest.raises(DownloadError) as e:
            stream_download(srv.url("/a.dcm"), tmp_path / "a.dcm", tries=2, sleep=no_sleep, timeout=5)
        assert srv.n("/a.dcm") == 2
    assert not (tmp_path / "a.dcm").exists() and not part_path(tmp_path / "a.dcm").exists()
    assert e.value.retryable is True  # 通信の失敗は，あとで取り直せば直るかもしれない


def test_a_persistent_server_error_stays_retryable_for_a_later_pass(tmp_path):
    with GcsLikeServer({"/a.dcm": BODY}) as srv:
        srv.fail["/a.dcm"] = 99
        with pytest.raises(DownloadError, match="503") as e:
            stream_download(srv.url("/a.dcm"), tmp_path / "a.dcm", tries=2, sleep=no_sleep)
    assert e.value.retryable is True


def test_an_existing_file_of_the_right_size_is_not_fetched_again(tmp_path):
    dest = tmp_path / "a.dcm"
    dest.write_bytes(BODY)
    with GcsLikeServer({"/a.dcm": b"other"}) as srv:
        res = stream_download(srv.url("/a.dcm"), dest, size=len(BODY))
        assert srv.n("/a.dcm") == 0
    assert res.skipped and dest.read_bytes() == BODY


def test_on_chunk_counts_successes_and_cancels_failed_attempts(tmp_path):
    total = []
    with GcsLikeServer({"/a.dcm": BODY, "/b.dcm": BODY}, bad_hash={"/b.dcm"}) as srv:
        stream_download(srv.url("/a.dcm"), tmp_path / "a.dcm", chunk=50_000, on_chunk=total.append)
        assert sum(total) == len(BODY)
        total.clear()
        with pytest.raises(DownloadError):
            stream_download(srv.url("/b.dcm"), tmp_path / "b.dcm", chunk=50_000, tries=2, sleep=no_sleep, on_chunk=total.append)
    assert sum(total) == 0  # 失敗した試行のぶんは取り消されている


def test_stop_event_aborts_without_retrying(tmp_path):
    stop = threading.Event()
    stop.set()
    with GcsLikeServer({"/a.dcm": BODY}) as srv:
        with pytest.raises(DownloadError, match="中断"):
            stream_download(srv.url("/a.dcm"), tmp_path / "a.dcm", stop=stop)
        assert srv.n("/a.dcm") == 0


# --------------------------------------------------------------------------- バッチ


def make_slides(srv, tmp_path, spec):
    """spec: {slide_id: [(path, body)]} → SlideFetch のリスト（本文は srv.files に入れる）．"""
    slides = []
    for sid, files in spec.items():
        fetches = []
        for path, body in files:
            srv.files[path] = body
            fetches.append(Fetch(srv.url(path), tmp_path / sid / os.path.basename(path), size=len(body)))
        slides.append(SlideFetch(sid, fetches))
    return slides


def test_batch_downloader_fetches_all_slides_in_parallel_and_reports_each_slide_once(tmp_path):
    spec = {f"s{i}": [(f"/s{i}/f{j}.dcm", os.urandom(20_000 + i * 100 + j)) for j in range(3)] for i in range(6)}
    seen, chunks = [], []
    with GcsLikeServer({}) as srv:
        slides = make_slides(srv, tmp_path, spec)
        bd = BatchDownloader(streams=4, chunk=8192, on_slide=seen.append, on_chunk=chunks.append, sleep=no_sleep)
        out = bd.run(slides)
    assert [o.slide_id for o in out] == list(spec)
    assert sorted(o.slide_id for o in seen) == sorted(spec)  # 1 スライド 1 回
    assert all(o.ok and o.n_files == 3 for o in out)
    for sid, files in spec.items():
        for path, body in files:
            assert (tmp_path / sid / os.path.basename(path)).read_bytes() == body
    assert sum(chunks) == sum(len(b) for fs in spec.values() for _, b in fs) == sum(o.bytes for o in out)


def test_a_failing_slide_does_not_stop_the_others_and_its_remaining_files_are_skipped(tmp_path):
    spec = {
        "good1": [("/g1/a.dcm", os.urandom(1000))],
        "bad": [("/bad/a.dcm", os.urandom(1000)), ("/bad/b.dcm", os.urandom(1000)), ("/bad/c.dcm", os.urandom(1000))],
        "good2": [("/g2/a.dcm", os.urandom(1000))],
    }
    with GcsLikeServer({}) as srv:
        slides = make_slides(srv, tmp_path, spec)
        del srv.files["/bad/a.dcm"]  # 1 つ目が 404
        bd = BatchDownloader(streams=1, sleep=no_sleep)
        out = {o.slide_id: o for o in bd.run(slides)}
        assert srv.n("/bad/b.dcm") == 0 and srv.n("/bad/c.dcm") == 0  # 失敗したスライドの残りは取らない
    assert out["good1"].ok and out["good2"].ok and not out["bad"].ok and "404" in out["bad"].error
    assert out["bad"].retryable is False  # 404 は取り直しても無駄


def test_the_outcome_says_whether_a_failure_is_worth_retrying_later(tmp_path):
    spec = {"gone": [("/gone/a.dcm", b"x" * 100)], "flaky": [("/flaky/a.dcm", b"y" * 100)], "bad_md5": [("/bad/a.dcm", b"z" * 100)], "fine": [("/fine/a.dcm", b"w" * 100)]}
    with GcsLikeServer({}, bad_hash={"/bad/a.dcm"}) as srv:
        slides = make_slides(srv, tmp_path, spec)
        del srv.files["/gone/a.dcm"]
        srv.fail["/flaky/a.dcm"] = 99
        out = {o.slide_id: o for o in BatchDownloader(streams=2, tries=2, sleep=no_sleep).run(slides)}
    assert [(k, o.ok, o.retryable) for k, o in sorted(out.items())] == [
        ("bad_md5", False, False), ("fine", True, True), ("flaky", False, True), ("gone", False, False),
    ]


def test_files_already_present_are_counted_as_skipped(tmp_path):
    body = os.urandom(5000)
    with GcsLikeServer({}) as srv:
        slides = make_slides(srv, tmp_path, {"s": [("/s/a.dcm", body), ("/s/b.dcm", body)]})
        (tmp_path / "s").mkdir(exist_ok=True)
        (tmp_path / "s" / "a.dcm").write_bytes(body)
        out = BatchDownloader(streams=2).run(slides)[0]
        assert srv.n("/s/a.dcm") == 0 and srv.n("/s/b.dcm") == 1
    assert out.ok and out.n_skipped == 1 and out.bytes == len(body)


def test_a_stop_event_marks_unfinished_slides_failed(tmp_path):
    stop = threading.Event()
    stop.set()
    with GcsLikeServer({}) as srv:
        slides = make_slides(srv, tmp_path, {"s": [("/s/a.dcm", os.urandom(100))]})
        out = BatchDownloader(streams=1, stop=stop).run(slides)
    assert not out[0].ok and "中断" in out[0].error


def test_downloader_waits_for_the_disk_guard(tmp_path):
    sleeps = []
    guard = DiskGuard(tmp_path, 1000, free_fn=lambda: 100 if len(sleeps) < 2 else 5_000, sleep=sleeps.append, poll_s=7)
    with GcsLikeServer({}) as srv:
        slides = make_slides(srv, tmp_path, {"s": [("/s/a.dcm", os.urandom(100))]})
        out = BatchDownloader(streams=1, guard=guard).run(slides)
    assert out[0].ok and sleeps == [7, 7]


# --------------------------------------------------------------------------- 空きの見張り


def test_disk_guard_room_and_wait_logic(tmp_path):
    values = [10_000, 10_000]
    guard = DiskGuard(tmp_path, 1000, free_fn=lambda: values[0])
    assert guard.has_room(0) and guard.has_room(9000) and not guard.has_room(9001)
    # 足りない間は待ち，空きが戻ったら返る
    waits = []
    g2 = DiskGuard(tmp_path, 1000, free_fn=lambda: 500 if len(waits) < 3 else 2000, sleep=waits.append, poll_s=3, log_every_s=0)
    assert g2.wait_for_room(0) is True and waits == [3, 3, 3]


def test_disk_guard_returns_false_when_stopped(tmp_path):
    stop = threading.Event()
    g = DiskGuard(tmp_path, 1000, free_fn=lambda: 0, poll_s=0.01)
    threading.Timer(0.05, stop.set).start()
    assert g.wait_for_room(0, stop) is False


def test_may_start_batch_needs_a_free_raw_slot_and_enough_space(tmp_path):
    enough = DiskGuard(tmp_path, 300, free_fn=lambda: 1000)
    short = DiskGuard(tmp_path, 300, free_fn=lambda: 299)
    assert may_start_batch(0, 2, enough) == (True, "")
    assert may_start_batch(1, 2, enough)[0] is True
    ok, why = may_start_batch(2, 2, enough)
    assert not ok and "2 バッチ" in why
    ok, why = may_start_batch(1, 2, short)
    assert not ok and "下限" in why
    assert may_start_batch(1, 2, None)[0] is True


def test_clean_stale_parts_only_removes_part_files(tmp_path):
    (tmp_path / "b000" / "s").mkdir(parents=True)
    keep = tmp_path / "b000" / "s" / "a.dcm"
    keep.write_bytes(b"x")
    (tmp_path / "b000" / "s" / "b.dcm.part").write_bytes(b"y")
    (tmp_path / "c.part").write_bytes(b"z")
    assert clean_stale_parts(tmp_path) == 2
    assert keep.exists() and not (tmp_path / "c.part").exists()
    assert clean_stale_parts(tmp_path / "none") == 0


# --------------------------------------------------------------------------- GDC


GDC_BODY = os.urandom(5 * 1024 * 1024 + 123)


def test_gdc_download_assembles_chunks_and_checks_md5(tmp_path):
    md5 = hashlib.md5(GDC_BODY).hexdigest()
    with RangeServer({"/data/FILE1": GDC_BODY}) as srv:
        api = srv.url("")
        got = []
        res = gdc_download_file(
            "FILE1", tmp_path / "s" / "x.svs", size=len(GDC_BODY), md5_hex=md5, api=api, connections=4, chunk_bytes=1 << 20,
            on_chunk=got.append,
        )
        n_req = srv.n_requests("/data/FILE1")
    assert (tmp_path / "s" / "x.svs").read_bytes() == GDC_BODY
    assert not part_path(tmp_path / "s" / "x.svs").exists()
    assert res.bytes == len(GDC_BODY) and n_req == 6 and sum(got) == len(GDC_BODY)


def test_gdc_download_retries_a_failing_chunk_request(tmp_path):
    md5 = hashlib.md5(GDC_BODY).hexdigest()
    with RangeServer({"/data/FILE1": GDC_BODY}) as srv:
        srv.failures["/data/FILE1"] = 2
        gdc_download_file("FILE1", tmp_path / "x.svs", size=len(GDC_BODY), md5_hex=md5, api=srv.url(""), connections=2,
                          chunk_bytes=2 << 20, base_wait=0.01)
    assert (tmp_path / "x.svs").read_bytes() == GDC_BODY


def test_gdc_download_rejects_a_wrong_md5_and_leaves_nothing(tmp_path):
    with RangeServer({"/data/FILE1": GDC_BODY[:300_000]}) as srv:
        with pytest.raises(DownloadError, match="md5"):
            gdc_download_file("FILE1", tmp_path / "x.svs", size=300_000, md5_hex="0" * 32, api=srv.url(""), connections=2,
                              chunk_bytes=100_000, file_tries=2)
        assert srv.n_requests("/data/FILE1") == 6  # 3 区切り × 2 回
    assert not (tmp_path / "x.svs").exists() and not part_path(tmp_path / "x.svs").exists()


def test_gdc_download_turns_a_network_failure_into_a_download_error_and_leaves_no_part_file(tmp_path):
    """途中のチャンクが再試行を尽くすと NetworkError が出る．以前はそのまま漏れて，まばらな .part が残った．"""
    body = GDC_BODY[:300_000]
    with RangeServer({"/data/F": body}) as srv:
        srv.failures["/data/F"] = 10**6  # ずっと 503
        dest = tmp_path / "s" / "x.svs"
        with pytest.raises(DownloadError, match="NetworkError") as e:
            gdc_download_file("F", dest, size=len(body), md5_hex=hashlib.md5(body).hexdigest(), api=srv.url(""), connections=2,
                              chunk_bytes=100_000, tries=2, base_wait=0.01, file_tries=1)
    assert e.value.retryable is True
    assert not dest.exists() and not part_path(dest).exists()


def test_gdc_download_cancels_the_bytes_of_an_attempt_that_failed_in_the_middle_of_the_file(tmp_path):
    """途中のチャンクが再試行を尽くして失敗しても，それまでに数えたバイト数は取り消す（取り直しで二重に数えない）．"""
    body = GDC_BODY[:300_000]
    seen = []
    with RangeServer({"/data/F": body}) as srv:
        srv.fail_starts["/data/F"] = {200_000: 10**6}  # 最後のチャンクだけずっと 503
        with pytest.raises(DownloadError):
            gdc_download_file("F", tmp_path / "x.svs", size=len(body), md5_hex=hashlib.md5(body).hexdigest(), api=srv.url(""), connections=1,
                              chunk_bytes=100_000, tries=2, base_wait=0.01, on_chunk=seen.append)
    assert seen[:2] == [100_000, 100_000] and seen[-1] == -200_000 and sum(seen) == 0
    assert not (tmp_path / "x.svs").exists() and not part_path(tmp_path / "x.svs").exists()


def test_gdc_download_counts_each_attempt_once_when_the_md5_does_not_match(tmp_path):
    from itertools import accumulate

    body = GDC_BODY[:300_000]
    seen = []
    with RangeServer({"/data/F": body}) as srv:
        with pytest.raises(DownloadError, match="md5"):
            gdc_download_file("F", tmp_path / "x.svs", size=len(body), md5_hex="0" * 32, api=srv.url(""), connections=2, chunk_bytes=100_000,
                              file_tries=2, on_chunk=seen.append)
    assert sum(seen) == 0 and max(accumulate(seen)) <= len(body)  # 最初からやり直した 2 回目のぶんを足しても，全体の大きさを超えない
    assert sum(n for n in seen if n > 0) == 2 * len(body) and sum(n for n in seen if n < 0) == -2 * len(body)


def test_gdc_download_reports_the_whole_file_once_after_a_successful_download(tmp_path):
    body = GDC_BODY[:300_000]
    seen = []
    with RangeServer({"/data/F": body}) as srv:
        gdc_download_file("F", tmp_path / "x.svs", size=len(body), md5_hex=hashlib.md5(body).hexdigest(), api=srv.url(""), connections=3,
                          chunk_bytes=100_000, on_chunk=seen.append)
    assert sum(seen) == len(body) and all(n > 0 for n in seen)


def test_gdc_download_skips_a_complete_file_and_rejects_a_changed_size(tmp_path):
    body = GDC_BODY[:100_000]
    dest = tmp_path / "x.svs"
    dest.write_bytes(body)
    with RangeServer({"/data/F": body}) as srv:
        res = gdc_download_file("F", dest, size=len(body), md5_hex=hashlib.md5(body).hexdigest(), api=srv.url(""))
        assert res.skipped and srv.n_requests() == 0
        dest.unlink()
        with pytest.raises(DownloadError, match="大きさ"):
            gdc_download_file("F", dest, size=len(body) + 5, md5_hex="0" * 32, api=srv.url(""), connections=1, chunk_bytes=50_000,
                              tries=1, base_wait=0.01)
        assert not part_path(dest).exists()  # 失敗した試行の書きかけは残さない


@pytest.mark.network
def test_real_idc_instance_has_a_matching_goog_md5(tmp_path):
    # IDC v24 の TCGA-LUAD のスライドの最小のインスタンス（約 0.5 MB）
    series = "0adcabc7-bf70-4a7a-99cf-5d08944fe690"
    inst = "b8f4cd78-bea5-4e55-a7c3-b5e7101dcbfa"
    res = stream_download(f"https://storage.googleapis.com/idc-open-data/{series}/{inst}.dcm", tmp_path / "a.dcm", size=543544)
    assert res.bytes == 543544 and res.md5_hex == "87f00b45ec0a896327dfa5630981f934"
    assert fetch.part_path(tmp_path / "a.dcm").exists() is False
