"""plan の試験で使う作り物の世界．x40・x20・gbm のスライドとマスク（ホールドアウトを含む）と，マスクを総当たりで数える関数．"""

import numpy as np
import pandas as pd
import yaml
from PIL import Image

from pathssl.data.core import config
from pathssl.data.core.config import Workspace
from pathssl.data.masks import geometry
from pathssl.data.tiles import plan
from pathssl.data.tiles.grid import make_grid, target_available


def brute_counts(mask, grid):
    """候補ごとに足跡を切り出して数える（足跡がマスクの外にはみ出す分は数えない）．"""
    h, w = mask.shape
    tissue = np.zeros((grid.n_y, grid.n_x), dtype=np.uint32)
    artifact = np.zeros((grid.n_y, grid.n_x), dtype=np.uint32)
    for j in range(grid.n_y):
        for i in range(grid.n_x):
            sub = mask[max(grid.ya[j], 0) : min(grid.yb[j], h), max(grid.xa[i], 0) : min(grid.xb[i], w)]
            tissue[j, i] = int((sub == 1).sum())
            artifact[j, i] = int(((sub >= 2) & (sub <= 6)).sum())
    return tissue, artifact


MPP_SPECS = {
    # 種類: (レベル 0 の幅, 高さ, MPP0, マスクの MPP)
    "x40": (12000, 9000, 0.25, 1.5),  # マスクは 2000 × 1500
    "x20": (6000, 4500, 0.5, 1.5),  # 2000 × 1500．0.25 は作れない
    "gbm": (3000, 2000, 0.5015, 1.0),  # 1505 × 1003
}


def synthetic_mask(rng, kind):
    w0, h0, mpp0, mmpp = MPP_SPECS[kind]
    geom = geometry.mask_geometry(w0, h0, mpp0, mmpp)
    mw, mh = geom.canvas_w, geom.canvas_h
    m = np.full((mh, mw), 7, dtype=np.uint8)
    vw, vh = geom.valid_w, geom.valid_h
    # 組織の長方形を 2 つと，アーチファクトを少し
    for _ in range(2):
        x0, y0 = int(rng.integers(0, vw // 2)), int(rng.integers(0, vh // 2))
        m[y0 : y0 + int(rng.integers(vh // 3, vh // 2 + 2)), x0 : x0 + int(rng.integers(vw // 3, vw // 2 + 2))] = 1
    for v in (2, 4, 6):
        x0, y0 = int(rng.integers(0, vw - 60)), int(rng.integers(0, vh - 60))
        m[y0 : y0 + 50, x0 : x0 + 50] = v
    m[:, vw:] = 0
    m[vh:, :] = 0
    return m


class World:
    """TCGA-AA（x40 が 5 枚と x20 が 3 枚）と TCGA-BB（x40 が 2 枚と gbm が 2 枚）．ホールドアウトは 3 枚．"""

    def __init__(self, tmp_path, totals=None):
        self.root = tmp_path / "work"
        self.masks_dir = tmp_path / "masks"
        self.masks = {}
        rng = np.random.default_rng(42)
        rows = []
        spec = [("TCGA-AA", "x40", 5), ("TCGA-AA", "x20", 3), ("TCGA-BB", "x40", 2), ("TCGA-BB", "gbm", 2)]
        n = 0
        for proj, kind, count in spec:
            for _ in range(count):
                w0, h0, mpp0, mmpp = MPP_SPECS[kind]
                m = synthetic_mask(rng, kind)
                name = f"{proj}-{n:04d}-01Z-00-DX1.{n:08d}-aaaa-bbbb-cccc-dddddddddddd.svs"
                rel = f"{proj}/mask_qc/{name}_mask.png"
                path = self.masks_dir / rel
                path.parent.mkdir(parents=True, exist_ok=True)
                Image.fromarray(m, mode="L").save(path)
                self.masks[f"slide-{n}"] = m
                rows.append(
                    {
                        "slide_id": f"slide-{n}",
                        "slide_barcode": name.split(".")[0],
                        "patient_id": f"{proj}-{n:04d}",
                        "project": proj,
                        "split": "holdout" if n in (2, 8, 10) else "pretrain",
                        "width": w0,
                        "height": h0,
                        "mpp": mpp0,
                        "mask_file": rel,
                        "mask_mpp": mmpp,
                        "mask_width": m.shape[1],
                        "mask_height": m.shape[0],
                        "included": True,
                        "kind": kind,
                    }
                )
                n += 1
        # 対象外のスライドと，マスクの対応がないスライドも混ぜる
        rows.append(dict(rows[0], slide_id="slide-excluded", included=False))
        self.slides = pd.DataFrame(rows)
        (self.root / "meta").mkdir(parents=True)
        self.slides.drop(columns=["kind"]).to_parquet(self.root / "meta" / "slides.parquet", index=False)
        extra = tmp_path / "extra.yaml"
        extra.write_text(
            yaml.safe_dump({"allocation": {"totals": totals or {"m025": 400, "m050": 300, "m100": 40, "m200": None}}, "plan": {"workers": 1}}),
            encoding="utf-8",
        )
        self.extra = extra

    def workspace(self, root=None, **overrides):
        extra = self.extra
        if overrides:
            extra = self.extra.with_name("extra2.yaml")
            base = yaml.safe_load(self.extra.read_text(encoding="utf-8"))
            extra.write_text(yaml.safe_dump(config.deep_merge(base, overrides)), encoding="utf-8")
        cfg = config.load_config([config.DEFAULT_CONFIG, extra], auto_local=False)
        return Workspace(root=root or self.root, cfg=cfg, masks_dir=self.masks_dir)

    def run(self, ws, **kw):
        return plan.run_plan(ws, slides_path=self.root / "meta" / "slides.parquet", **kw)

    def expected_counts(self, sid, code, ws):
        """マスクを総当たりで数えた，候補（組織の割合 >= 下限）の平坦な番号と各画素数．"""
        row = self.slides[self.slides["slide_id"] == sid].iloc[0]
        m = self.masks[sid]
        geom = geometry.mask_geometry(int(row.width), int(row.height), float(row.mpp), float(row.mask_mpp), actual_size=m.shape[::-1])
        target = dict(ws.cfg.targets)[code]
        tol = float(ws.cfg.at("tiles.upsample_tolerance"))
        if not target_available(float(row.mpp), target, tol):
            return None
        g = make_grid(code, target, tile=392, mpp0=float(row.mpp), width=int(row.width), height=int(row.height), scale=geom.scale)
        t, a = brute_counts(m, g)
        area = g.area()
        frac = t / np.maximum(area, 1)
        cand = np.flatnonzero((frac >= float(ws.cfg.at("tiles.min_tissue_frac"))).ravel())
        return g, t, a, area, cand
