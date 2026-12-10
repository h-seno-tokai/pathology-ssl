import json

import pandas as pd
import pytest

from pathssl.data.core.files import JsonlCache, atomic_path, atomic_write_json, atomic_write_parquet, atomic_write_text


def test_atomic_write_replaces_and_leaves_no_temp_files(tmp_path):
    p = tmp_path / "a" / "b.txt"
    atomic_write_text(p, "one")
    atomic_write_text(p, "two")
    assert p.read_text() == "two"
    assert [x.name for x in p.parent.iterdir()] == ["b.txt"]


def test_atomic_path_failure_keeps_old_file(tmp_path):
    p = tmp_path / "f.bin"
    p.write_bytes(b"old")
    with pytest.raises(RuntimeError):
        with atomic_path(p) as tmp:
            tmp.write_bytes(b"partial")
            raise RuntimeError("crash")
    assert p.read_bytes() == b"old"
    assert [x.name for x in tmp_path.iterdir()] == ["f.bin"]


def test_atomic_write_parquet_roundtrip(tmp_path):
    df = pd.DataFrame({"a": [1, 2], "b": ["x", None]})
    atomic_write_parquet(df, tmp_path / "t.parquet")
    back = pd.read_parquet(tmp_path / "t.parquet")
    assert back["a"].tolist() == [1, 2] and back["b"].isna().tolist() == [False, True]


def test_atomic_write_json_sorted_and_utf8(tmp_path):
    atomic_write_json(tmp_path / "x.json", {"b": 1, "a": "日本語"})
    text = (tmp_path / "x.json").read_text(encoding="utf-8")
    assert json.loads(text) == {"a": "日本語", "b": 1} and text.index('"a"') < text.index('"b"')


def test_jsonl_cache_last_record_wins_and_survives_torn_line(tmp_path):
    path = tmp_path / "c.jsonl"
    with JsonlCache(path) as c:
        c.append({"file_id": "a", "v": 1})
        c.append({"file_id": "a", "v": 2})
        c.append({"file_id": "b", "v": 3})
    with open(path, "a") as fh:
        fh.write('{"file_id": "c", "v"')  # 途中で止まった行
    c2 = JsonlCache(path)
    assert {k: v["v"] for k, v in c2.load().items()} == {"a": 2, "b": 3}
    c2.append({"file_id": "d", "v": 4})  # 壊れた行の後ろでも次の行は壊れない
    c2.close()
    assert {k: v["v"] for k, v in JsonlCache(path).load().items()} == {"a": 2, "b": 3, "d": 4}
