"""学習の設定の読み込み．共通の値のファイル（``base.yaml``）に，``configs/train/base.local.yaml``（パスなど，追跡しない）と，
学習ごとのファイル（``--config`` で足したもの）を，この順に重ね（後のものが強い），``--set`` の上書きをかける．

設定は最上位に ``version: 2`` を持つ（型と既定値は ``pathssl.train.schema``）．読み込むときにすべての階層の知らない
キーと，``--set`` の上書きのキーを止め，型と値の範囲を確かめる．

実行環境に依存する値（データの場所，予約の一覧，出力の場所）は ``paths`` にあり，追跡するファイルには書かない．
環境変数 ``PATHSSL_NO_LOCAL_CONFIG=1`` のときは ``base.local.yaml`` を重ねない（試験を実行環境ごとの設定から切り離す）．
"""

from __future__ import annotations

import copy
import os
import re
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import yaml

NO_LOCAL_ENV = "PATHSSL_NO_LOCAL_CONFIG"
PATH_KEYS = ("data_root", "reserved", "runs", "probe", "probe_labels", "probe_nuclei", "probe_segpath")


def deep_merge(base: dict, over: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in over.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def local_config_enabled() -> bool:
    """同じ場所の ``*.local.yaml`` を重ねるか（環境変数 ``PATHSSL_NO_LOCAL_CONFIG`` が 1 なら重ねない）．"""
    return os.environ.get(NO_LOCAL_ENV, "") != "1"


def _read(path: Path) -> dict:
    with open(path, encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    if not isinstance(data, dict):
        raise ValueError(f"設定のファイルの最上位は辞書でなければならない: {path}")
    return data


# 中のキーを base.yaml で決めない節（値を受け取る側の表で確かめる．pathssl.train.schema）
METHOD_SECTION_NAMES = ("ca", "ijepa")  # 手法の節（pathssl.train.schema.METHOD_SECTIONS）
CURRENT_OPEN = (("model",), ("augment",), ("mask",), *((m, "indep_aug") for m in METHOD_SECTION_NAMES))


def local_file(base: Path) -> Path | None:
    """``base`` に重ねるローカルの設定（``base`` と同じ場所の ``base.local.yaml``）．"""
    local = base.parent / "base.local.yaml"
    return local if local.is_file() else None


def _is_open(path: tuple[str, ...], open_: tuple[tuple[str, ...], ...]) -> bool:
    return any(path[:len(o)] == o for o in open_)


def unknown_keys(tree: dict, data: dict, open_: tuple[tuple[str, ...], ...], prefix: tuple[str, ...] = ()) -> list[str]:
    """``data`` のキーのうち，``tree``（共通の値の設定）に無いもの（すべての階層．``open_`` の節の中は見ない）．"""
    out = []
    for k, v in data.items():
        path = (*prefix, k)
        if _is_open(path, open_):
            continue
        if k not in tree:
            out.append(".".join(path))
        elif isinstance(v, dict) and isinstance(tree[k], dict):
            out += unknown_keys(tree[k], v, open_, path)
    return out


def _override(cfg: dict, item: str, tree: dict, open_: tuple[tuple[str, ...], ...]) -> None:
    key, sep, value = item.partition("=")
    if not sep:
        raise ValueError(f"上書きは key=value の形: {item!r}")
    parts = tuple(key.split("."))
    node, ref = cfg, tree
    for i, p in enumerate(parts):
        if _is_open(parts[:i + 1], open_):
            ref = None  # この先は値を受け取る側の表で確かめる
        elif ref is None or not isinstance(ref, dict) or p not in ref:
            raise ValueError(f"上書きのキーが設定に無い: {key!r}")
        else:
            ref = ref[p]
        if i < len(parts) - 1:
            if node.get(p) is None:
                node[p] = {}
            elif not isinstance(node[p], dict):
                raise ValueError(f"上書きのキー {key!r} の途中の {p!r} は辞書ではない")
            node = node[p]
    node[parts[-1]] = _scalar(yaml.safe_load(value))


_FLOAT = re.compile(r"[-+]?(\d+\.?\d*|\.\d+)[eE][-+]?\d+")


def _scalar(v):
    """YAML 1.1 は小数点のない指数の表記（1e-3）を文字列として読むので，数にする（--set optim.lr=1e-3 など）．"""
    return float(v) if isinstance(v, str) and _FLOAT.fullmatch(v) else v


def load_layered_config(files: Iterable[str | Path], base: str | Path, overrides: Iterable[str] = ()) -> dict[str, Any]:
    """学習でない設定（``configs/bench``，``configs/patch``）の読み込み: ``base`` に同じ場所の ``base.local.yaml`` と
    ``files`` を重ね，``overrides`` をかける．最上位の知らないキーだけを止める（中の値はそれぞれの読み手が確かめる）．"""
    base = Path(base)
    files = [Path(f) for f in files]
    cfg = _read(base)
    known = set(cfg)
    local = base.with_name(base.stem + ".local.yaml")
    chain = [local] if local.is_file() and local_config_enabled() else []
    chain += [f for f in files if f.resolve() != base.resolve()]
    for f in chain:
        data = _read(f)
        unknown = set(data) - known
        if unknown:
            raise ValueError(f"{f} に不明な項目: {sorted(unknown)}")
        cfg = deep_merge(cfg, data)
    for item in overrides:
        key, sep, value = item.partition("=")
        if not sep:
            raise ValueError(f"上書きは key=value の形: {item!r}")
        node = cfg
        parts = key.split(".")
        for p in parts[:-1]:
            node = node.setdefault(p, {})
        node[parts[-1]] = yaml.safe_load(value)
    cfg["config_files"] = [str(base)] + [str(f) for f in chain]
    return cfg


def load_train_config(files: Iterable[str | Path], base: str | Path | None = None,
                      overrides: Iterable[str] = ()) -> dict[str, Any]:
    """設定を重ねて返す．``overrides`` は ``"optim.lr=1e-4"`` の形（値は YAML として読む）．知らないキー，型，値の範囲の
    誤りは ``ValueError``（``pathssl.train.schema.ConfigError``）で止める．"""
    from pathssl.train.schema import VERSION, ConfigError, defaults, key_tree, section_defaults, validate

    files = [Path(f) for f in files]
    if base is None:
        if not files:
            raise ValueError("設定のファイルがない")
        base = files[0].with_name("base.yaml")
    base = Path(base)
    cfg = _read(base)
    if cfg.get("version") != VERSION:
        raise ConfigError(f"{base}: 設定の version が {VERSION} でない: {cfg.get('version')!r}")
    cfg = deep_merge(defaults(), cfg)
    kt = key_tree()
    # 手法の節は，使わない手法の節のキーも確かめる（null の節は型の既定値のキーで確かめる）
    tree = deep_merge(kt, {k: v for k, v in cfg.items() if not (v is None and isinstance(kt.get(k), dict))})
    open_ = CURRENT_OPEN
    local = local_file(base)
    chain = [local] if local is not None and local_config_enabled() else []
    chain += [f for f in files if f.resolve() != base.resolve()]
    for f in chain:
        data = _read(f)
        unknown = unknown_keys(tree, data, open_)
        if unknown:
            raise ValueError(f"{f} に不明な項目: {sorted(unknown)}")
        cfg = deep_merge(cfg, data)
    for item in overrides:
        _override(cfg, item, tree, open_)
    cfg["config_files"] = [str(base)] + [str(f) for f in chain]
    # 使う手法の節を既定値で埋め，値の無い（null の）手法の節は置かない
    sec = section_defaults((cfg.get("ssl") or {}).get("method"))
    if sec is not None:
        cfg[cfg["ssl"]["method"]] = deep_merge(sec, cfg.get(cfg["ssl"]["method"]) or {})
    for m in METHOD_SECTION_NAMES:
        if m in cfg and cfg[m] is None:
            del cfg[m]
    validate(cfg)
    return cfg


def repo_root(cfg: dict) -> Path | None:
    """読み込んだ共通の値のファイル（``config_files`` の先頭）の上の ``configs`` の親（リポジトリの根）．無ければ None．"""
    files = cfg.get("config_files") or []
    if not files:
        return None
    for d in Path(files[0]).resolve().parents:
        if d.name == "configs":
            return d.parent
    return None


def resolve_path(cfg: dict, value: str) -> Path:
    """``paths`` の値のパス．相対のパスはリポジトリの根（``repo_root``）から読む（根が分からなければ今の場所から）．"""
    p = Path(value).expanduser()
    root = repo_root(cfg)
    return root / p if not p.is_absolute() and root is not None else p


def optional_path(cfg: dict, key: str) -> Path | None:
    """``paths.<key>``（null なら None）．"""
    v = (cfg.get("paths") or {}).get(key)
    return resolve_path(cfg, v) if v else None


def require_paths(cfg: dict, *keys: str) -> dict[str, Path]:
    paths = cfg.get("paths") or {}
    missing = [k for k in keys if not paths.get(k)]
    if missing:
        raise SystemExit(f"paths に {missing} がない（configs/train/base.local.yaml か --set paths.<名前>=... で与える）")
    return {k: resolve_path(cfg, paths[k]) for k in keys}
