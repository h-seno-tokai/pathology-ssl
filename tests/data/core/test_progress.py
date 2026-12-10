import json
import logging

from pathssl.data.core.progress import Progress, human_bytes, human_duration


class Clock:
    def __init__(self):
        self.t = 100.0

    def __call__(self):
        return self.t


def make(tmp_path, clock, **kw):
    logger = logging.getLogger("test-progress")
    logger.propagate = True
    return Progress(4, label="scan", path=tmp_path / "p.json", milestones=(25, 50, 100), log=logger, clock=clock, **kw)


def test_milestones_are_logged_once(tmp_path, caplog):
    clock = Clock()
    pg = make(tmp_path, clock, log_every_s=1e9)
    with caplog.at_level(logging.INFO, logger="test-progress"):
        pg.advance(1)
        pg.advance(1)
        pg.advance(1)
        pg.advance(1)
    marks = [r.getMessage() for r in caplog.records if r.getMessage().startswith("MILESTONE")]
    assert [m.split()[1] for m in marks] == ["25%", "50%", "100%"]  # 75% は設定にない．50% を超えた後の 75% 分は 100% でまとめて出る


def test_one_step_can_cross_several_milestones(tmp_path, caplog):
    pg = make(tmp_path, Clock(), log_every_s=1e9)
    with caplog.at_level(logging.INFO, logger="test-progress"):
        pg.advance(4)
    marks = [r.getMessage().split()[1] for r in caplog.records if r.getMessage().startswith("MILESTONE")]
    assert marks == ["25%", "50%", "100%"]


def test_snapshot_rate_eta_and_json(tmp_path):
    clock = Clock()
    pg = make(tmp_path, clock, write_every_s=0)
    clock.t += 10
    pg.advance(2, nbytes=2000)
    pg.advance(1, failed=True)
    snap = pg.snapshot()
    assert (snap["done"], snap["failed"], snap["total"]) == (3, 1, 4)
    assert snap["fraction"] == 0.75 and snap["bytes_done"] == 2000
    assert snap["rate_per_s"] == 0.3 and snap["eta_s"] == round(1 / 0.3, 1)
    on_disk = json.loads((tmp_path / "p.json").read_text())
    assert on_disk["done"] == 3 and on_disk["label"] == "scan"
    clock.t += 5
    pg.advance(1)
    final = pg.finish()
    assert final["done"] == 4 and json.loads((tmp_path / "p.json").read_text())["done"] == 4


def test_eta_uses_bytes_when_the_total_is_known(tmp_path):
    clock = Clock()
    pg = Progress(10, label="dl", total_bytes=1000, clock=clock)
    clock.t += 10
    pg.advance(1, nbytes=100)
    assert pg.snapshot()["eta_s"] == 90.0  # 残り 900 バイトを 10 バイト/秒で


def test_json_is_not_rewritten_more_often_than_write_every_s(tmp_path):
    clock = Clock()
    pg = make(tmp_path, clock, write_every_s=60)
    pg.advance(1)
    first = (tmp_path / "p.json").read_text()
    clock.t += 1
    pg.advance(1)
    assert (tmp_path / "p.json").read_text() == first
    clock.t += 61
    pg.advance(1)
    assert json.loads((tmp_path / "p.json").read_text())["done"] == 3


def test_zero_total_is_complete():
    pg = Progress(0, label="x", clock=Clock())
    assert pg.snapshot()["fraction"] == 1.0 and pg.snapshot()["eta_s"] == 0.0


def test_start_done_counts_in_the_fraction_but_not_in_the_rate(tmp_path, caplog):
    clock = Clock()
    logger = logging.getLogger("test-progress")
    logger.propagate = True
    pg = Progress(10, label="tile", milestones=(25, 50, 75, 100), log=logger, clock=clock, start_done=6, log_every_s=1e9)
    clock.t += 10
    with caplog.at_level(logging.INFO, logger="test-progress"):
        pg.advance(1)  # 7/10: 25% と 50% は再開前に済んでいるので出し直さず，75% はまだ
        pg.advance(1)  # 8/10: 75%
        pg.advance(2)  # 10/10
    marks = [r.getMessage().split()[1] for r in caplog.records if r.getMessage().startswith("MILESTONE")]
    assert marks == ["75%", "100%"]
    snap = pg.snapshot()
    assert snap["done"] == 10 and snap["fraction"] == 1.0
    assert snap["rate_per_s"] == 0.4  # この実行で済ませた 4 件を 10 秒で


def test_human_formatters():
    assert human_bytes(999) == "999 B"
    assert human_bytes(13_180_000_000_000) == "13.18 TB"
    assert human_duration(59) == "59s" and human_duration(61) == "1m01s" and human_duration(3661) == "1h01m01s"
