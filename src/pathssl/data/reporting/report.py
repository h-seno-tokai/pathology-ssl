"""報告の作成（report サブコマンドの本体）．件数・バイト数・シャード・速度・失敗・位置合わせの要約と，目で確かめる QC 画像を ``<root>/reports/<名前>/`` に作る．

    pathssl-data report --work-dir <dir> [--pilot] [--name NAME]

- ``report.md``（人が読む要約）と ``report.json``，表の CSV（``counts.csv`` ほか）．
- 倍率ごとに，ランダムに選んだタイルの 8 × 8 の格子（``qc_grid_<magcode>.jpg``）．縮尺と組織らしさを見る．
- 3 枚のスライドで，サムネイルに GrandQC のマスクの値（色）と選んだタイルの枠を重ねた図（``overlay_<バーコード>.jpg``）．
  マスクと画像の位置が合っているか，枠が組織の上にあるかを見る．
- ``--pilot`` は試運転（``<work-dir>/pilot``）の出力を対象にする．試運転なら，全スライドを処理するのにかかる時間の見積りも付ける．
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd

from pathssl.data.core.config import Workspace
from pathssl.data.core.files import atomic_write_bytes, atomic_write_json, atomic_write_text
from pathssl.data.core.layout import SPLITS, RunLayout, read_json
from pathssl.data.core.progress import human_bytes, human_duration
from pathssl.data.pipeline.batches import Batch
from pathssl.data.pipeline.marks import redact_paths, redaction_pairs
from pathssl.data.pipeline.runner import build_slides_table
from pathssl.data.pipeline.settings import align_params_from_config
from pathssl.data.reporting.images import jpeg_bytes_of, overlay_slide, pick_overlay_slides, qc_grid
from pathssl.data.tiles import plan


# --------------------------------------------------------------------------- 読み込み


# 報告に使う列だけ読む（全体では 2,000 万行を超えるので，メモリを抑える）
REPORT_TILE_COLUMNS = ("key", "shard", "split", "magcode", "project", "slide_id", "x", "y", "side0", "jpeg_bytes")


def load_tiles(layout: RunLayout) -> pd.DataFrame:
    files = sorted(layout.tiles.rglob("*.parquet")) if layout.tiles.is_dir() else []
    if not files:
        return pd.DataFrame({c: pd.Series(dtype="object") for c in REPORT_TILE_COLUMNS})
    return pd.concat([pd.read_parquet(p, columns=list(REPORT_TILE_COLUMNS)) for p in files], ignore_index=True)


def load_batch_marks(layout: RunLayout) -> dict[int, dict[str, dict[str, Any]]]:
    out: dict[int, dict[str, dict[str, Any]]] = defaultdict(dict)
    d = layout.state / "batch"
    if d.is_dir():
        for p in sorted(d.glob("b*.json")):
            name, stage = p.name[:-5].split(".", 1)
            mark = read_json(p)
            if mark is not None:
                out[int(name[1:])][stage] = mark
    return out


def load_slide_marks(layout: RunLayout) -> dict[str, dict[str, Any]]:
    d = layout.state / "slides"
    out: dict[str, dict[str, Any]] = {}
    if d.is_dir():
        for p in d.glob("*.json"):
            mark = read_json(p)
            if mark:
                out[p.stem] = mark
    return out


def load_slides_table(ws: Workspace, layout: RunLayout) -> pd.DataFrame:
    """``<root>/slides.parquet``．なければマニフェストと印から組み立てる．実行時のエラー文のこの計算機のパスは置き換える（報告は公開用にコピーされる）．"""
    pairs = redaction_pairs(ws, layout)
    if layout.slides_parquet.exists():
        df = pd.read_parquet(layout.slides_parquet)
        if "run_error" in df.columns:
            df["run_error"] = [redact_paths(x, pairs) if isinstance(x, str) else x for x in df["run_error"]]
        return df
    manifest = pd.read_parquet(ws.slides_parquet)
    plan_json = read_json(layout.batch_plan)
    batches = [Batch.from_json(d) for d in (plan_json or {}).get("batches", [])]
    return build_slides_table(manifest, layout, batches, [c for c, _ in ws.cfg.targets], redact=pairs)


def planned_counts(ws: Workspace, slides: pd.DataFrame, codes: Sequence[str]) -> pd.DataFrame:
    """スライドごと・倍率ごとの plan が選んだ枚数（slide_id，n_sel_<code>）．plan の summary がなければ selected から数える．"""
    path = ws.plan / "summary.parquet"
    ids = set(slides["slide_id"])
    if path.exists():
        df = pd.read_parquet(path)
        df = df[df["slide_id"].isin(ids)]
        if all(f"n_sel_{c}" in df.columns for c in codes):
            return df[["slide_id", *[f"n_sel_{c}" for c in codes]]].reset_index(drop=True)
    rows = []
    for sid in slides["slide_id"]:
        p = plan.selected_path(ws, sid)
        n = pd.read_parquet(p)["magcode"].value_counts().to_dict() if p.exists() else {}
        rows.append({"slide_id": sid, **{f"n_sel_{c}": int(n.get(c, 0)) for c in codes}})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- 集計


def md_table(header: Sequence[str], rows: Sequence[Sequence[Any]]) -> str:
    out = ["| " + " | ".join(str(h) for h in header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def fmt_int(n: Any) -> str:
    return "-" if n is None or (isinstance(n, float) and np.isnan(n)) else f"{int(n):,}"


def count_table(ws: Workspace, slides: pd.DataFrame, tiles: pd.DataFrame, codes: Sequence[str]) -> pd.DataFrame:
    """(split, magcode, project) ごとの plan が選んだ枚数と書いた枚数（長い形式）．"""
    planned = planned_counts(ws, slides, codes).merge(slides[["slide_id", "split", "project"]], on="slide_id")
    rows = []
    for split in SPLITS:
        for code in codes:
            p = planned[planned["split"] == split].groupby("project")[f"n_sel_{code}"].sum()
            w = tiles[(tiles["split"] == split) & (tiles["magcode"] == code)].groupby("project").size()
            for project in sorted(set(p.index) | set(w.index)):
                rows.append({"split": split, "magcode": code, "project": project, "planned": int(p.get(project, 0)), "written": int(w.get(project, 0))})
    return pd.DataFrame(rows, columns=["split", "magcode", "project", "planned", "written"])


def tile_bytes_table(tiles: pd.DataFrame, codes: Sequence[str]) -> list[dict[str, Any]]:
    out = []
    for code in codes:
        g = tiles[tiles["magcode"] == code]["jpeg_bytes"]
        if not len(g):
            out.append({"magcode": code, "tiles": 0})
            continue
        out.append({"magcode": code, "tiles": int(len(g)), "total": int(g.sum()), "mean": float(g.mean()), "median": float(g.median()),
                    "p05": float(g.quantile(0.05)), "p95": float(g.quantile(0.95))})
    return out


def shard_table(layout: RunLayout, codes: Sequence[str]) -> list[dict[str, Any]]:
    out = []
    for split in SPLITS:
        for code in codes:
            d = layout.shard_dir(split, code)
            sizes = sorted(p.stat().st_size for p in d.glob("*.tar")) if d.is_dir() else []
            if sizes:
                out.append({"split": split, "magcode": code, "shards": len(sizes), "total": int(sum(sizes)), "min": sizes[0], "median": float(np.median(sizes)), "max": sizes[-1]})
    return out


def throughput(batch_marks: dict[int, dict[str, dict[str, Any]]], slides: pd.DataFrame, workers: int | None) -> dict[str, Any]:
    dl_bytes = sum(m["downloaded"].get("bytes", 0) for m in batch_marks.values() if "downloaded" in m)
    dl_sec = sum(m["downloaded"].get("seconds", 0.0) for m in batch_marks.values() if "downloaded" in m)
    tiled = slides[slides["run_status"] == "tiled"] if "run_status" in slides else slides.iloc[0:0]
    tile_s = pd.to_numeric(tiled.get("tile_seconds"), errors="coerce") if len(tiled) else pd.Series(dtype=float)
    written_cols = [c for c in tiled.columns if c.startswith("n_written_")]
    n_tiles = int(tiled[written_cols].fillna(0).to_numpy().sum()) if written_cols else 0
    total_s = pd.to_numeric(tiled.get("total_seconds"), errors="coerce") if len(tiled) else pd.Series(dtype=float)
    per_worker = n_tiles / float(tile_s.sum()) if len(tile_s) and tile_s.sum() > 0 else None
    return {
        "download_bytes": int(dl_bytes),
        "download_seconds": float(dl_sec),
        "download_mb_per_s": (dl_bytes / dl_sec / 1e6) if dl_sec > 0 else None,
        "tiled_slides": int(len(tiled)),
        "tiles": n_tiles,
        "tile_seconds_sum": float(tile_s.sum()) if len(tile_s) else 0.0,
        "tiles_per_s_per_worker": per_worker,
        "slide_seconds_mean": float(total_s.mean()) if len(total_s) else None,
        "slide_seconds_median": float(total_s.median()) if len(total_s) else None,
        "tile_seconds_per_slide_mean": float(tile_s.mean()) if len(tile_s) else None,
        "merge_seconds": float(sum(m["sharded"].get("seconds", 0.0) for m in batch_marks.values() if "sharded" in m)),
        "tile_stage_seconds": float(sum(m["tiled"].get("seconds", 0.0) for m in batch_marks.values() if "tiled" in m)),
        "workers": workers,
    }


def estimate_full_run(tp: dict[str, Any], slides_total: int, bytes_total: int, workers: int) -> dict[str, Any] | None:
    """試運転の速度から，全スライドの所要時間の見積り（取得と，タイル化（スライドあたりの平均 × 枚数 ÷ ワーカー数）の大きい方が律速）．"""
    if not tp.get("tiled_slides") or not tp.get("slide_seconds_mean"):
        return None
    tile_total_s = tp["slide_seconds_mean"] * slides_total / max(workers, 1)
    dl_total_s = bytes_total / (tp["download_mb_per_s"] * 1e6) if tp.get("download_mb_per_s") else None
    out = {"tiling_hours": tile_total_s / 3600, "download_hours": None if dl_total_s is None else dl_total_s / 3600, "workers": workers}
    out["bottleneck_hours"] = max(v for v in (out["tiling_hours"], out["download_hours"]) if v is not None)
    return out


def recall_rule_settings(cfg) -> dict[str, float]:
    """報告に使う recall の規則の値．``run`` と同じ読み方・同じ検査（正しくなければ ``SystemExit``）．規則が無効（``recall_min`` が null）なら 0.95 とみなす．"""
    try:
        align = align_params_from_config(cfg)
    except ValueError as e:
        raise SystemExit(f"設定が正しくない: {e}") from None
    return {"recall_min": align.recall_min or 0.95, "precision_floor": align.recall_precision_floor, "max_mask_frac": align.recall_max_mask_frac}


def alignment_table(slides: pd.DataFrame, iou_min: float = 0.5, recall_rule: dict[str, float] | None = None) -> dict[str, Any]:
    """位置合わせの IoU の分布と，基準未満のスライドの内訳．``recall_rule`` は recall の規則の値（``recall_min``，``precision_floor``，``max_mask_frac``）．
    あれば，IoU が基準未満のスライドのうち，その規則を満たす枚数も数える（``slides.parquet`` に ``align_mask_frac`` があるとき）．"""
    iou = pd.to_numeric(slides.get("align_iou"), errors="coerce").dropna()
    if not len(iou):
        return {}
    # 判定は画像の組織の 3 通りの最大（既定）．彩度の大津の二値化だけの規則なら除外されるが，実際にはタイル化したスライドの数
    sat = pd.to_numeric(slides["align_iou_sat"], errors="coerce") if "align_iou_sat" in slides else pd.Series(np.nan, index=slides.index)
    tiled = slides["run_status"] == "tiled" if "run_status" in slides else pd.Series(False, index=slides.index)
    tiled_below_sat = int(((sat < iou_min) & tiled).sum()) if sat.notna().any() else None
    low = slides.loc[iou.sort_values().index[:10]].reindex(
        columns=["slide_barcode", "project", "mask_match", "align_iou", "align_precision", "align_recall", "run_status", "run_reason"]
    ).fillna("")
    prec = (pd.to_numeric(slides["align_precision"], errors="coerce") if "align_precision" in slides else pd.Series(np.nan, index=slides.index)).reindex(iou.index)
    below = iou < 0.5
    out = {
        "n": int(len(iou)), "min": float(iou.min()), "p05": float(iou.quantile(0.05)), "median": float(iou.median()), "p95": float(iou.quantile(0.95)),
        "below_0.5": int(below.sum()), "below_0.6": int((iou < 0.6).sum()), "iou_min": iou_min, "tiled_below_sat_min": tiled_below_sat,
        # IoU が基準未満でも，マスクの非背景の 85% 以上が画像の組織に載っている（位置は合っていて，マスクが組織の一部しか覆っていない）
        "below_0.5_precision_ge_0.85": int((below & (prec >= 0.85)).sum()), "lowest": low.to_dict("records"),
    }
    if "align_rule" in slides:
        rules = slides["align_rule"].fillna("").astype(str)
        out["rules"] = {k: int(v) for k, v in rules[rules != ""].value_counts().sort_index().items()}
    if recall_rule and "align_mask_frac" in slides:
        recall = pd.to_numeric(slides["align_recall"], errors="coerce").reindex(iou.index)
        mask_frac = pd.to_numeric(slides["align_mask_frac"], errors="coerce").reindex(iou.index)
        ok = below & (recall >= recall_rule["recall_min"]) & (prec >= recall_rule["precision_floor"]) & (mask_frac <= recall_rule["max_mask_frac"])
        out["recall_rule"] = {**recall_rule, "below_and_passing": int(ok.sum())}
    return out


# --------------------------------------------------------------------------- 本体


def build_report(ws: Workspace, layout: RunLayout, name: str = "latest", *, workers: int | None = None) -> dict[str, Any]:
    cfg = ws.cfg
    codes = [c for c, _ in cfg.targets]
    recall_rule = recall_rule_settings(cfg)  # 設定が正しくなければ，何も書く前に止まる
    out_dir = layout.reports / name
    out_dir.mkdir(parents=True, exist_ok=True)
    slides = load_slides_table(ws, layout)
    tiles = load_tiles(layout)
    batch_marks = load_batch_marks(layout)
    salt = str(cfg.at("shards.shuffle_salt"))

    # ---- 件数
    counts = count_table(ws, slides, tiles, codes)
    counts.to_csv(out_dir / "counts.csv", index=False)
    by_sc = counts.groupby(["split", "magcode"])[["planned", "written"]].sum().reset_index()
    # ---- バイト・シャード
    bytes_rows = tile_bytes_table(tiles, codes)
    shard_rows = shard_table(layout, codes)
    # ---- 速度
    workers = workers or int(cfg.at("tiling.workers"))
    tp = throughput(batch_marks, slides, workers)
    est = None
    if layout.pilot:
        main = pd.read_parquet(ws.slides_parquet) if ws.slides_parquet.exists() else None
        if main is not None:
            inc = main[main["included"].astype(bool)]
            est = estimate_full_run(tp, len(inc), int(inc["download_bytes"].sum()), workers)
    # ---- 除外・失敗
    excl = slides[slides["exclude_reason"].fillna("") != ""]
    excl_by = excl.groupby(["exclude_reason", "project"]).size().unstack(fill_value=0) if len(excl) else pd.DataFrame()
    excl_by.to_csv(out_dir / "exclusions.csv")
    failures = slides[(slides["run_status"] == "excluded")][["slide_barcode", "project", "run_reason", "run_error"]] if "run_status" in slides else pd.DataFrame()
    align = alignment_table(slides, float(cfg.at("tiling.mask_iou_min", 0.5)), recall_rule)
    # ---- 色
    marks = load_slide_marks(layout)
    colors = defaultdict(int)
    for m in marks.values():
        c = m.get("color")
        if c:
            colors[f"{c['photometric'] or 'SVS'}{'（YCbCr → RGB に変換）' if c.get('ycc_converted') else ''}"] += 1
    # ---- 画像
    images: list[str] = []
    grid, tile_px = int(cfg.at("report.grid", 8)), int(cfg.at("report.tile_px", 192))
    for code in codes:
        img = qc_grid(layout, tiles, code, grid=grid, tile_px=tile_px, salt=salt)
        if img is not None:
            atomic_write_bytes(out_dir / f"qc_grid_{code}.jpg", jpeg_bytes_of(img))
            images.append(f"qc_grid_{code}.jpg")
    if len(slides) and "run_status" in slides:
        for s in pick_overlay_slides(slides, int(cfg.at("report.overlay_slides", 3)), salt):
            img = overlay_slide(layout, tiles, s)
            if img is not None:
                fname = f"overlay_{s['slide_barcode']}.jpg"
                atomic_write_bytes(out_dir / fname, jpeg_bytes_of(img))
                images.append(fname)

    # ---- 文章
    L: list[str] = []
    L.append(f"# タイル化の報告（{'試運転' if layout.pilot else '本番'}）")
    L.append("")
    n_total = len(slides)
    status = slides["run_status"].value_counts().to_dict() if "run_status" in slides else {}
    L.append(f"- スライド {n_total:,} 枚: " + "，".join(f"{k} {v:,}" for k, v in sorted(status.items())))
    L.append(f"- タイル {len(tiles):,} 枚，シャード {sum(r['shards'] for r in shard_rows):,} 個，バッチ {len(batch_marks)} 個"
             f"（完了 {sum('done' in m for m in batch_marks.values())}）")
    L.append("")
    L.append("## 件数（plan が選んだ枚数 → 書いた枚数）")
    L.append("")
    rows = []
    for r in by_sc.itertuples():
        rows.append([r.split, r.magcode, fmt_int(r.planned), fmt_int(r.written), f"{(r.written / r.planned if r.planned else float('nan')):.1%}" if r.planned else "-"])
    L.append(md_table(["split", "magcode", "planned", "written", "written/planned"], rows))
    L.append("")
    L.append("プロジェクトごと（書いた / 選んだ．事前学習 + ホールドアウト）:")
    L.append("")
    piv = counts.groupby(["project", "magcode"])[["planned", "written"]].sum().reset_index()
    prows = []
    for project, g in piv.groupby("project"):
        d = {r.magcode: f"{r.written:,} / {r.planned:,}" for r in g.itertuples()}
        prows.append([project, *[d.get(c, "-") for c in codes]])
    L.append(md_table(["project", *codes], prows))
    L.append("")
    L.append("（split × magcode × project は ``counts.csv``）")
    L.append("")
    L.append("## タイルの大きさ（JPEG のバイト数）")
    L.append("")
    L.append(md_table(["magcode", "tiles", "total", "mean", "median", "p05", "p95"],
                      [[r["magcode"], fmt_int(r["tiles"]), human_bytes(r.get("total", 0)), human_bytes(r.get("mean", 0)), human_bytes(r.get("median", 0)),
                        human_bytes(r.get("p05", 0)), human_bytes(r.get("p95", 0))] for r in bytes_rows]))
    L.append("")
    L.append("## シャード")
    L.append("")
    L.append(md_table(["split", "magcode", "shards", "total", "min", "median", "max"],
                      [[r["split"], r["magcode"], r["shards"], human_bytes(r["total"]), human_bytes(r["min"]), human_bytes(r["median"]), human_bytes(r["max"])] for r in shard_rows]))
    L.append("")
    L.append("## 速度")
    L.append("")
    L.append(f"- 取得: {human_bytes(tp['download_bytes'])}，{human_duration(tp['download_seconds'])}"
             + (f"（{tp['download_mb_per_s']:.1f} MB/s）" if tp["download_mb_per_s"] else ""))
    L.append(f"- タイル化: {tp['tiled_slides']} 枚，タイル {tp['tiles']:,} 枚．ワーカー 1 つあたり "
             + (f"{tp['tiles_per_s_per_worker']:.1f} 枚/秒（読み・符号化の時間だけ）" if tp["tiles_per_s_per_worker"] else "-")
             + (f"．スライド 1 枚あたり（位置合わせを含む）平均 {tp['slide_seconds_mean']:.1f} 秒，中央値 {tp['slide_seconds_median']:.1f} 秒" if tp["slide_seconds_mean"] else ""))
    L.append(f"- バッチのタイル化 {human_duration(tp['tile_stage_seconds'])}，シャード書き出し {human_duration(tp['merge_seconds'])}")
    if est:
        L.append(f"- 見積り（全 {int(pd.read_parquet(ws.slides_parquet)['included'].sum()):,} 枚，ワーカー {est['workers']}）: タイル化 {est['tiling_hours']:.1f} 時間"
                 + (f"，取得 {est['download_hours']:.1f} 時間" if est["download_hours"] is not None else "") + f"．律速は大きい方（約 {est['bottleneck_hours']:.1f} 時間）")
    L.append("")
    L.append("## 除外・失敗")
    L.append("")
    if len(excl_by):
        L.append(md_table(["exclude_reason", "total", *list(excl_by.columns)], [[reason, int(excl_by.loc[reason].sum()), *[int(v) for v in excl_by.loc[reason]]] for reason in excl_by.index]))
    else:
        L.append("除外なし")
    if len(failures):
        L.append("")
        L.append("実行中に除外したスライド:")
        L.append("")
        L.append(md_table(["slide", "project", "reason", "error"], [[r.slide_barcode, r.project, r.run_reason, str(r.run_error)[:120]] for r in failures.head(30).itertuples()]))
    L.append("")
    L.append("## マスクの位置合わせ（画像の組織と GrandQC の非背景の IoU）")
    L.append("")
    if align:
        L.append(f"- {align['n']} 枚: 最小 {align['min']:.3f}，5% {align['p05']:.3f}，中央値 {align['median']:.3f}，95% {align['p95']:.3f}．0.5 未満 {align['below_0.5']}，0.6 未満 {align['below_0.6']}")
        L.append(f"- 0.5 未満のうち，マスクの非背景の 85% 以上が画像の組織に載っている（位置は合っていてマスクが組織の一部しか覆っていない）: {align['below_0.5_precision_ge_0.85']} 枚"
                 "（``tiling.mask_precision_min: 0.85`` で通せる）")
        rr = align.get("recall_rule")
        if rr:
            L.append(f"- 0.5 未満のうち，recall が {rr['recall_min']} 以上，precision が {rr['precision_floor']} 以上，マスクの非背景が検査の範囲の {rr['max_mask_frac']} 以下"
                     f"（画像の組織のほぼ全部をマスクが覆っている）: {rr['below_and_passing']} 枚（``tiling.align.recall_min`` で通せる）")
        if align.get("rules"):
            L.append("- 位置合わせを通した規則（``slides.parquet`` の ``align_rule``）: " + "，".join(f"{k} {v}" for k, v in align["rules"].items()))
        if align["tiled_below_sat_min"] is not None:
            L.append(f"- 判定は画像の組織の求め方 3 通り（sat・hue・loose）の IoU の最大．彩度の大津の二値化（sat）だけなら基準（{align['iou_min']}）未満になるが，タイル化したスライド: "
                     f"{align['tiled_below_sat_min']} 枚（``slides.parquet`` の ``align_iou_sat`` < {align['iou_min']} で数えられる）")
        L.append("")

        def _f(v) -> str:
            return f"{float(v):.3f}" if v != "" else "-"

        L.append(md_table(["slide", "project", "mask_match", "IoU", "precision", "recall", "status", "reason"],
                          [[r["slide_barcode"], r["project"], r["mask_match"], _f(r["align_iou"]), _f(r["align_precision"]), _f(r["align_recall"]), r["run_status"], r["run_reason"]]
                           for r in align["lowest"]]))
    else:
        L.append("記録なし")
    L.append("")
    if colors:
        L.append("## 色の扱い")
        L.append("")
        L.append("  " + "，".join(f"{k}: {v}" for k, v in sorted(colors.items())))
        L.append("")
    L.append("## QC 画像")
    L.append("")
    for f in images:
        L.append(f"- {f}")
    text = "\n".join(L) + "\n"
    atomic_write_text(out_dir / "report.md", text)
    summary = {
        "mode": "pilot" if layout.pilot else "full", "slides": status, "tiles": int(len(tiles)), "counts": by_sc.to_dict("records"), "tile_bytes": bytes_rows,
        "shards": shard_rows, "throughput": tp, "estimate": est, "alignment": {k: v for k, v in align.items() if k != "lowest"}, "colors": dict(colors), "images": images,
        "exclusions": excl.groupby("exclude_reason").size().to_dict() if len(excl) else {},
    }
    atomic_write_json(out_dir / "report.json", summary)
    return summary
