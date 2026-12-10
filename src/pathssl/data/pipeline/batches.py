"""バッチの計画: 対象のスライドを ``sha256(ソルト|slide_id)`` の順に並べて取得バイト数で切り，計画を ``state/batches.json`` に保存して再開のときに確かめる．"""

from __future__ import annotations

import json
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from pathssl.data.core.hashing import sha256_hex
from pathssl.data.core.layout import RunLayout, read_json, write_mark
from pathssl.data.core.log import get_logger
from pathssl.data.core.progress import human_bytes
from pathssl.data.pipeline.marks import RETRYABLE_REASONS, slide_mark, stage_done
from pathssl.data.pipeline.settings import RunSettings, recipe_changes, tool_versions
from pathssl.data.tiles import render

_log = get_logger("run")


# --------------------------------------------------------------------------- バッチの計画


@dataclass(frozen=True)
class Batch:
    index: int
    source: str  # idc / gdc
    slide_ids: tuple[str, ...]
    bytes: int

    def to_json(self) -> dict[str, Any]:
        return {"index": self.index, "source": self.source, "bytes": self.bytes, "slides": list(self.slide_ids)}

    @classmethod
    def from_json(cls, d: dict[str, Any]) -> Batch:
        return cls(int(d["index"]), str(d["source"]), tuple(d["slides"]), int(d["bytes"]))


def hash_order(slide_ids: Iterable[str], salt: str) -> list[str]:
    """``sha256(salt|slide_id)`` の昇順（同じなら slide_id の順）．"""
    return sorted(slide_ids, key=lambda sid: (sha256_hex(salt, sid), sid))


def cut_by_bytes(ids: Sequence[str], size_of: dict[str, int], budget: int) -> list[list[str]]:
    """順序を保ったまま，バイト数の累積が ``budget`` を超える手前で切る（1 枚で超えるスライドは単独のグループ）．"""
    groups: list[list[str]] = []
    cur: list[str] = []
    cur_bytes = 0
    for sid in ids:
        b = int(size_of[sid])
        if cur and cur_bytes + b > budget:
            groups.append(cur)
            cur, cur_bytes = [], 0
        cur.append(sid)
        cur_bytes += b
    if cur:
        groups.append(cur)
    return groups


def plan_batches(slides: pd.DataFrame, *, salt: str, batch_bytes: int) -> list[Batch]:
    """``slides``（``slide_id``，``source``，``download_bytes``）をバッチに分ける．IDC が先，GDC が最後．番号は 0 から．"""
    size_of = {sid: int(b) for sid, b in zip(slides["slide_id"], slides["download_bytes"])}
    out: list[Batch] = []
    for source in ("idc", "gdc"):
        ids = hash_order(slides.loc[slides["source"] == source, "slide_id"], salt)
        for group in cut_by_bytes(ids, size_of, batch_bytes):
            out.append(Batch(len(out), source, tuple(group), sum(size_of[s] for s in group)))
    return out


def select_pilot(slides: pd.DataFrame, n: int, salt: str) -> list[str]:
    """試運転のスライドを決定的に選ぶ（プロジェクトで層別）．

    プロジェクト数以上なら各プロジェクトに 1 枚ずつ，残りは D'Hondt 法（大きいプロジェクトほど多く）で割り当てる．
    プロジェクト数より少なければ，``sha256(salt|project)`` の順に ``n`` プロジェクトから 1 枚ずつ．
    プロジェクトの中は ``sha256(salt|slide_id)`` の順．戻り値は slide_id の昇順．
    """
    by_project: dict[str, list[str]] = {}
    for sid, project in zip(slides["slide_id"], slides["project"]):
        by_project.setdefault(project, []).append(sid)
    projects = sorted(by_project)
    quota = {p: 0 for p in projects}
    if n >= len(projects):
        quota = {p: 1 for p in projects}
        remaining = n - len(projects)
    else:
        for p in sorted(projects, key=lambda p: (sha256_hex(salt, p), p))[:n]:
            quota[p] = 1
        remaining = 0
    size = {p: len(v) for p, v in by_project.items()}
    while remaining > 0:
        candidates = [p for p in projects if quota[p] < size[p]]
        if not candidates:
            break
        best = max(candidates, key=lambda p: (size[p] / (quota[p] + 1), -projects.index(p)))
        quota[best] += 1
        remaining -= 1
    chosen: list[str] = []
    for p in projects:
        chosen += hash_order(by_project[p], salt)[: quota[p]]
    return sorted(chosen)


def slides_signature(slides: pd.DataFrame, salt: str, batch_bytes: int) -> str:
    key = {
        "salt": salt,
        "batch_bytes": int(batch_bytes),
        "slides": sorted((s, src, int(b)) for s, src, b in zip(slides["slide_id"], slides["source"], slides["download_bytes"])),
    }
    return sha256_hex(json.dumps(key, sort_keys=True))


def plan_signature(caps_path: Path) -> str | None:
    """``caps.json`` の，計画の内容を決める部分（設定と倍率ごとの上限など．作成日時は除く）のハッシュ．"""
    try:
        doc = json.loads(Path(caps_path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return sha256_hex(json.dumps({"settings": doc.get("settings"), "targets": doc.get("targets")}, sort_keys=True))


def _recipe_entry(settings: RunSettings) -> dict[str, Any]:
    recipe = settings.recipe()
    return {
        "at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "recipe_sha256": render.recipe_sha256(recipe), "recipe": recipe,
        "versions": tool_versions(),
    }


def load_or_create_batch_plan(
    layout: RunLayout, slides: pd.DataFrame, settings: RunSettings, *, plan_sig: str | None, write: bool = True, allow_recipe_change: bool = False
) -> list[Batch]:
    """保存した計画があれば読む（スライドの集合・設定・plan・タイル化と位置合わせの設定が変わっていたら止まる）．なければ作って保存する．

    タイル化・位置合わせの設定（``settings.recipe()``）は，計画を作ったときのものを ``recipe`` に記録する．再開のときに違っていたら，
    以後のバッチだけ出力の中身が変わってしまうので止まる（``allow_recipe_change`` なら警告して続け，新しい設定を ``recipe_history`` に足す）．
    OpenSlide・Pillow の版の違いは警告だけ．
    """
    sig = slides_signature(slides, settings.batch_salt, settings.batch_bytes)
    saved = read_json(layout.batch_plan)
    if saved is not None:
        problems = []
        if saved.get("signature") != sig:
            problems.append("対象のスライドの集合・取得バイト数・バッチの設定")
        if plan_sig is not None and saved.get("plan_signature") not in (None, plan_sig):
            problems.append("plan の結果（caps.json）")
        if problems:
            raise SystemExit(
                f"{layout.batch_plan} を作ったときから，{'と'.join(problems)}が変わっている．"
                "続けるなら元に戻す．最初からやり直すなら state/ shards/ tiles/ ごと消す"
            )
        entry = _recipe_entry(settings)
        doc = dict(saved)
        old = saved.get("recipe")
        if old is None:
            _log.warning("%s に recipe の記録がない（この版より前に作った計画）．今の設定を記録して続ける", layout.batch_plan)
            doc.update(recipe=entry["recipe"], recipe_sha256=entry["recipe_sha256"], versions=entry["versions"], recipe_history=[entry])
            if write:
                write_mark(layout.batch_plan, doc)
        elif old != entry["recipe"]:
            changes = recipe_changes(old, entry["recipe"])
            if not allow_recipe_change:
                raise SystemExit(
                    f"{layout.batch_plan} を作ったときから，タイル化・位置合わせの設定が変わっている（続けると，途中から出力の中身が変わる）: "
                    + "；".join(changes)
                    + "．元に戻す．意図した変更なら --allow-recipe-change を付けて再実行する（新しい設定は recipe_history に記録する）"
                )
            _log.warning("タイル化・位置合わせの設定が変わっているが，--allow-recipe-change なので続ける: %s", "；".join(changes))
            doc.update(recipe=entry["recipe"], recipe_sha256=entry["recipe_sha256"], versions=entry["versions"],
                       recipe_history=[*(saved.get("recipe_history") or []), entry])
            if write:
                write_mark(layout.batch_plan, doc)
        if saved.get("versions") and saved["versions"] != entry["versions"]:
            _log.warning("計画を作ったときと，ライブラリの版が違う: %s → %s", saved["versions"], entry["versions"])
        return [Batch.from_json(d) for d in saved["batches"]]
    batches = plan_batches(slides, salt=settings.batch_salt, batch_bytes=settings.batch_bytes)
    if write:
        entry = _recipe_entry(settings)
        write_mark(
            layout.batch_plan,
            {
                "version": 1,
                "created_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "signature": sig,
                "plan_signature": plan_sig,
                "salt": settings.batch_salt,
                "batch_bytes": settings.batch_bytes,
                "recipe": entry["recipe"],
                "recipe_sha256": entry["recipe_sha256"],
                "versions": entry["versions"],
                "recipe_history": [entry],
                "batches": [b.to_json() for b in batches],
            },
        )
    return batches


def add_retry_batches(
    layout: RunLayout, batches: list[Batch], slides: pd.DataFrame, settings: RunSettings, extra_reasons: Sequence[str] = ()
) -> tuple[list[Batch], list[str]]:
    """完了したバッチで，取り直せば直るかもしれない理由（``RETRYABLE_REASONS`` と ``extra_reasons``）で除外したスライドを，
    新しいバッチにして計画の末尾に足す（設定を変えたあとに ``mask_misaligned`` を取り直すときなどに ``extra_reasons`` を使う）．

    元のバッチからは外す．計画のファイルを先に更新してから，スライドと取得の印を消す（印のない所から，新しいバッチとして普通に処理される．
    更新と印の削除の間で止まっても，除外の印が残るだけで，どのバッチにも印にも載らないスライドは出ない）．
    戻り値は (新しい計画，移したスライドの ID)．
    """
    failed: list[str] = []
    reasons = RETRYABLE_REASONS | set(extra_reasons)
    for b in batches:
        if not stage_done(layout, b.index, "done"):
            continue  # 完了前のバッチの取得の失敗は，再実行で自然に取り直される
        for sid in b.slide_ids:
            m = slide_mark(layout, sid)
            if m and m["status"] == "excluded" and m.get("reason") in reasons:
                failed.append(sid)
    if not failed:
        return batches, []
    fs = set(failed)
    by_id = slides.set_index("slide_id", drop=False)
    size_of = {sid: int(by_id.loc[sid, "download_bytes"]) for sid in by_id.index}
    kept = [Batch(b.index, b.source, tuple(x for x in b.slide_ids if x not in fs), sum(size_of[x] for x in b.slide_ids if x not in fs)) for b in batches]
    new: list[Batch] = []
    index = max(b.index for b in batches) + 1
    for source in ("idc", "gdc"):
        ids = hash_order([sid for sid in failed if by_id.loc[sid, "source"] == source], settings.batch_salt + "|retry")
        for group in cut_by_bytes(ids, size_of, settings.batch_bytes):
            new.append(Batch(index, source, tuple(group), sum(size_of[x] for x in group)))
            index += 1
    plan_doc = read_json(layout.batch_plan) or {}
    plan_doc["batches"] = [b.to_json() for b in [*kept, *new]]
    write_mark(layout.batch_plan, plan_doc)  # 先に計画を書く．ここで止まっても，除外の印は残っているので，印のないスライドが残らない
    for sid in failed:
        layout.slide_state(sid).unlink(missing_ok=True)
        layout.download_state(sid).unlink(missing_ok=True)
    return [*kept, *new], failed


def print_plan(batches: list[Batch], layout: RunLayout) -> None:
    done = {b.index for b in batches if stage_done(layout, b.index, "done")}
    print(f"バッチ {len(batches)} 個，スライド {sum(len(b.slide_ids) for b in batches)} 枚，取得 {human_bytes(sum(b.bytes for b in batches))}")
    for b in batches:
        stages = [s for s in ("downloaded", "tiled", "sharded", "done") if stage_done(layout, b.index, s)]
        print(f"  b{b.index:03d}  {b.source}  スライド {len(b.slide_ids):4d} 枚  {human_bytes(b.bytes):>10}  {stages[-1] if stages else '-'}")
    print(f"完了 {len(done)} 個，未完了 {len(batches) - len(done)} 個")
