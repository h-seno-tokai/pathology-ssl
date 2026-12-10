"""再開用の full の残し方（log.keep_full_every）と，空きが足りないときの逃がし（log.offload_dir）の試験（pathssl.train.ckpt）．"""
from __future__ import annotations

import os
import subprocess
import sys
import textwrap
import types
from pathlib import Path

import pytest

from pathssl.train import ckpt as C

REPO = Path(__file__).resolve().parents[2]


def _expected(saves: list[int], interval: int, every: int | None, keep: int, final: int) -> set[int]:
    """各 k·every（k ≥ 1）を初めて超えた（または等しい）保存，新しい keep 個，最終．"""
    out = set(saves[-keep:]) | {final}
    if every:
        k = 1
        while k * every <= saves[-1]:
            out.add(min(s for s in saves if s >= k * every))
            k += 1
    return out


@pytest.mark.parametrize("interval,every", [
    (1_000_448, 5_000_000),  # ckpt_every 1M（バッチ 1,024 で 977 ステップ）
    (1_000_000, 5_000_000),  # 5M ちょうどに保存がある（等しいものを残す）
    (5_000_192, 5_000_000),  # 保存の間隔が K より少し大きい（すべて残す．最初の保存も）
    (5_000_000, 5_000_000),
    (2_000_000, 3_000_000),  # 間隔が K の約数でない
    (1_000_448, None),       # 今までの挙動（新しい keep_full 個と最終だけ）
])
def test_plan_keeps_first_save_past_each_multiple_latest_and_final(interval, every):
    n = 23
    saves = [i * interval for i in range(1, n + 1)]
    final = saves[-1] + interval // 3  # 最終は間隔の倍数でない
    saves.append(final)
    keep = 2
    remove, offload = C.plan_fulls(saves, interval, keep, final, every)
    kept = set(saves) - set(remove)
    assert kept == _expected(saves, interval, every, keep, final)
    assert set(remove) & set(offload) == set()
    # 逃がしてよいのは，残すもののうち新しい keep 個と最終を除いたもの
    assert set(offload) == kept - set(saves[-keep:]) - {final}
    assert remove == sorted(remove) and offload == sorted(offload)


def test_plan_boundaries():
    K = 5_000_000
    # 等しいものは残し，その次は残さない
    assert C.is_milestone(5_000_000, 1_000_000, K) and not C.is_milestone(6_000_000, 1_000_000, K)
    assert not C.is_milestone(4_000_000, 1_000_000, K)
    # 最初の保存: 間隔が K 以上なら残す，K より小さければ（k = 0 の境界は数えないので）残さない
    assert C.is_milestone(5_000_192, 5_000_192, K) and not C.is_milestone(1_000_448, 1_000_448, K)
    assert not C.is_milestone(10_000_000, 1_000_000, None)
    # 最終は古い側にあっても消さず，逃がさない．keep_full 0 は今までどおり何も消さない
    remove, offload = C.plan_fulls([1, 2, 3, 4, 5], 1, 2, 2, None)
    assert remove == [1, 3] and offload == []
    remove, offload = C.plan_fulls([5, 10, 15, 20], 5, 1, 10, 10)
    assert remove == [5, 15] and offload == []
    assert C.plan_fulls([1, 2, 3], 1, 0, 3, None) == ([], [])


def test_list_fulls_sorts_by_number_and_ignores_part_and_subdirs(tmp_path):
    (tmp_path / "full_999000064.pt").write_bytes(b"a")
    (tmp_path / "full_1000000512.pt").write_bytes(b"b")  # 10 桁（名前の並びでは 9 桁より前に来る）
    (tmp_path / "full_001000448.pt.part").write_bytes(b"c")
    (tmp_path / "teacher_001000448.pt").write_bytes(b"d")
    (tmp_path / "keep").mkdir()
    (tmp_path / "keep" / "full_000500000.pt").write_bytes(b"e")
    got = C.list_fulls(tmp_path)
    assert sorted(got) == [999000064, 1000000512]
    remove, _ = C.plan_fulls(got, 1_000_448, 1, 2_000_000_000, None)
    assert remove == [999000064]


# --------------------------------------------------------------------------- 逃がし


def _logs():
    msgs: list[str] = []
    return msgs, msgs.append


def test_offloader_moves_with_fsync_and_removes_local_only_after_rename(tmp_path, monkeypatch):
    src_dir, dst = tmp_path / "ssd" / "ckpt", tmp_path / "nas" / "RUN" / "ckpt"
    src_dir.mkdir(parents=True)
    data = os.urandom(3 * 2 ** 20 + 17)
    src = src_dir / "full_005000192.pt"
    src.write_bytes(data)
    seen = []
    real_replace, real_fsync = os.replace, os.fsync

    def replace(a, b):
        # rename の時点で，.part は書き終えて fsync してあり，ローカルはまだある
        seen.append(("replace", Path(a).name, Path(a).stat().st_size, src.exists()))
        return real_replace(a, b)

    def fsync(fd):
        seen.append(("fsync",))
        return real_fsync(fd)

    monkeypatch.setattr(C.os, "replace", replace)
    monkeypatch.setattr(C.os, "fsync", fsync)
    msgs, log = _logs()
    off = C.Offloader(dst, log)
    assert off.submit(src)
    off.close()
    assert (dst / src.name).read_bytes() == data
    assert not src.exists() and not (dst / (src.name + ".part")).exists()
    assert seen[0] == ("fsync",) and seen[1] == ("replace", src.name + ".part", len(data), True)
    assert any("逃がした" in m for m in msgs)


def test_offloader_keeps_local_on_failure(tmp_path, monkeypatch):
    src_dir, dst = tmp_path / "ssd", tmp_path / "nas"
    src_dir.mkdir()
    src = src_dir / "full_010000384.pt"
    src.write_bytes(b"x" * 1000)

    def short_copy(fi, fo, n):  # 書きかけで終わる（大きさが合わない）
        fo.write(fi.read(10))

    monkeypatch.setattr(C.shutil, "copyfileobj", short_copy)
    msgs, log = _logs()
    off = C.Offloader(dst, log)
    off.submit(src)
    off.close()
    assert src.read_bytes() == b"x" * 1000
    assert not (dst / src.name).exists() and not (dst / (src.name + ".part")).exists()
    assert any("逃がせなかった" in m for m in msgs)
    # 書けない場所（ファイル）を指しても学習は止めず，ローカルを残す．同じファイルをもう一度予約できる
    monkeypatch.undo()
    (tmp_path / "file").write_bytes(b"")
    msgs, log = _logs()
    off = C.Offloader(tmp_path / "file" / "ckpt", log)
    assert off.submit(src)
    off.close()
    assert src.exists() and any("逃がせなかった" in m for m in msgs)


def test_offloader_overwrites_stale_part_and_skips_duplicates(tmp_path):
    src_dir, dst = tmp_path / "ssd", tmp_path / "nas"
    src_dir.mkdir()
    dst.mkdir()
    src = src_dir / "full_015000576.pt"
    src.write_bytes(b"y" * 5000)
    (dst / (src.name + ".part")).write_bytes(b"stale")  # 前に殺された学習の残り
    off = C.Offloader(dst, lambda m: None)
    gate = __import__("threading").Event()
    real = off._move
    off._move = lambda p: (gate.wait(), real(p))
    assert off.submit(src)
    assert not off.submit(src)  # 移している間の同じファイルは予約しない
    gate.set()
    off.close()
    assert (dst / src.name).read_bytes() == b"y" * 5000 and not (dst / (src.name + ".part")).exists()
    assert not src.exists()
    # 移し終えた（もうない）ファイルの予約は何もしない
    off._move = real
    off.submit(src)
    off.close()


def test_killed_during_copy_leaves_only_part(tmp_path):
    """写している途中でプロセスが殺されても，ローカルは消えず .part が残るだけ．"""
    src_dir, dst = tmp_path / "ssd", tmp_path / "nas"
    src_dir.mkdir()
    src = src_dir / "full_020000768.pt"
    src.write_bytes(b"z" * 100_000)
    script = textwrap.dedent(f"""
        import os, signal, time
        from pathssl.train import ckpt as C
        def copy(fi, fo, n):
            fo.write(fi.read(1000)); fo.flush()
            os.kill(os.getpid(), signal.SIGKILL)
            time.sleep(60)
        C.shutil.copyfileobj = copy
        off = C.Offloader({str(dst)!r})
        off.submit({str(src)!r})
        off.close()
    """)
    p = subprocess.run([sys.executable, "-c", script], cwd=REPO, timeout=60)
    assert p.returncode != 0
    assert src.read_bytes() == b"z" * 100_000
    assert (dst / (src.name + ".part")).stat().st_size == 1000 and not (dst / src.name).exists()


# --------------------------------------------------------------------------- 学習のループの中の残し方と逃がし（Engine._prune_fulls）


def _fake_trainer(interval_steps: int, batch: int, total: int, every, offloader, min_free_gb: float):
    return types.SimpleNamespace(ckpt_every=interval_steps, batch=batch, keep_full=2, sched=types.SimpleNamespace(total=total),
                                 keep_full_every=every, offloader=offloader, offload_min_free_gb=min_free_gb)


@pytest.mark.parametrize("min_free_gb", [0.0, 1e12])
def test_prune_in_training_keeps_and_offloads_only_older_milestones(tmp_path, min_free_gb):
    from pathssl.train.engine import Engine

    ck = tmp_path / "ssd" / "runs" / "RUN" / "ckpt"
    ck.mkdir(parents=True)
    keep = ck / "keep"
    keep.mkdir()
    batch, steps, total = 1024, 977, 977 * 23 + 300  # ckpt_every 1M，最後の保存は間隔の倍数でない
    dest = tmp_path / "nas" / "RUN" / "ckpt"
    off = C.Offloader(dest, lambda m: None)
    tr = _fake_trainer(steps, batch, total, 5_000_000, off, min_free_gb)
    saves = [s * batch for s in range(steps, total, steps)] + [total * batch]
    for i, s in enumerate(saves):
        path = ck / f"full_{s:09d}.pt"
        path.write_bytes(str(s).encode())
        if i == 0:
            os.link(path, keep / path.name)  # keep/ のハードリンクには触れない
        (ck / "full_999999999.pt.part").write_bytes(b"")  # 書きかけは数えない
        Engine._prune_fulls(tr, ck)
    off.close()
    want = _expected(saves, steps * batch, 5_000_000, 2, total * batch)
    local = set(C.list_fulls(ck))
    moved = set(C.list_fulls(dest)) if dest.exists() else set()
    if min_free_gb == 0:
        assert local == want and moved == set()
    else:
        # 新しい 2 個と最終はローカルに残り，ほかの残すものは逃がした先にある
        assert local == set(saves[-2:]) and moved == want - set(saves[-2:])
        for s in moved:
            assert (dest / f"full_{s:09d}.pt").read_bytes() == str(s).encode()
        assert not list(dest.glob("*.part"))
    assert (keep / f"full_{saves[0]:09d}.pt").exists() and (ck / "full_999999999.pt.part").exists()


def test_prune_without_offload_dir_is_previous_behavior(tmp_path):
    from pathssl.train.engine import Engine

    ck = tmp_path / "ckpt"
    ck.mkdir()
    tr = _fake_trainer(10, 100, 55, None, None, 200.0)
    for s in (1000, 2000, 3000, 4000, 5000, 5500):
        (ck / f"full_{s:09d}.pt").write_bytes(b"")
        Engine._prune_fulls(tr, ck)
    assert sorted(C.list_fulls(ck)) == [5000, 5500]


# --------------------------------------------------------------------------- 設定


def _cfg(name):
    from tests.support.trainers import load_cfg

    return load_cfg(name)


def test_config_defaults_and_ca_settings():
    from pathssl.train.schema import defaults

    lg = defaults()["log"]
    assert lg["keep_full_every"] is None and lg["offload_dir"] is None and lg["keep_full"] == 2
    for name in ("d12.yaml", "ij-d12.yaml", "m12-plus.yaml"):
        lg = _cfg(name)["log"]
        assert lg["keep_full_every"] is None and lg["offload_dir"] is None
    cas = sorted(p.name for p in (REPO / "tests/fixtures/train").glob("ca-*.yaml") if not p.name.endswith("-aug.yaml"))
    assert cas
    for name in cas:
        lg = _cfg(name)["log"]
        assert lg["keep_full_every"] == 5_000_000, name
        assert lg["offload"] is True and lg["offload_dir"] is None, name  # 逃がす先は paths.offload（ローカルの設定）
        assert lg["offload_min_free_gb"] == 200, name
        assert lg["keep_full"] == 2, name
