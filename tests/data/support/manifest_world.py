"""manifest の試験で使う作り物の世界．GDC・IDC・SVS ヘッダの応答と，小さな PNG のマスク（通信なし）．"""

import pandas as pd
from PIL import Image

from pathssl.data.core.config import DEFAULT_CONFIG, Workspace, load_config
from pathssl.data.slides import manifest

META = "TCGA-BB-0003-06Z-00-DX1"  # 転移のスライド（施設名が GDC にない）
W, H, MPP = 3000, 2400, 0.5  # マスクの理論上の大きさは 1000 × 800
PAD = (7, 3)  # マスクの余白（許容の範囲内）


def barcode(tss, i, dx=1, sample="01"):
    return f"TCGA-{tss}-{i:04d}-{sample}Z-00-DX{dx}"


class World:
    """プロジェクト TCGA-AA（40 人）と TCGA-BB（12 人）．特別なスライドを数枚混ぜる．"""

    def __init__(self, tmp_path):
        self.tmp = tmp_path
        self.masks = tmp_path / "masks"
        self.slides = []  # dict(barcode, file_id, file_name, project, patient, special)
        n = 0
        for proj, tss, n_pat in (("TCGA-AA", "AA", 40), ("TCGA-BB", "BB", 12)):
            for i in range(n_pat):
                for dx in (1, 2) if i % 10 == 0 else (1,):
                    bc = barcode(tss, i, dx, sample="06" if (tss == "BB" and i == 3) else "01")
                    uid = f"{n:08d}-aaaa-bbbb-cccc-dddddddddddd"
                    self.slides.append(
                        {"barcode": bc, "file_id": f"fid-{n}", "file_name": f"{bc}.{uid.upper()}.svs", "project": proj, "patient": f"TCGA-{tss}-{i:04d}", "special": ""}
                    )
                    n += 1
        by = {s["barcode"]: s for s in self.slides}
        self.special = {
            barcode("AA", 1): "nompp",
            barcode("AA", 2): "hdrfail",
            barcode("AA", 3): "nomask",
            barcode("AA", 4): "badmask",
            barcode("AA", 5): "dimsbad",
            barcode("AA", 6): "ambig",
            barcode("AA", 7): "gdc",
            barcode("AA", 8): "byname",
            barcode("BB", 0): "late",
            META: "meta",
            barcode("AA", 10): "patmask",  # マスクの名前が患者 ID だけ
            barcode("AA", 12): "mpp1",  # マスクが 1.0 µm/px
            barcode("AA", 20): "patamb",  # 同じ大きさの 2 枚に同じ大きさの 2 つのマスク
            barcode("AA", 20, 2): "patamb",
            barcode("AA", 30): "patdist",  # 大きさの違う 2 枚に患者 ID だけの 2 つのマスク
            barcode("AA", 30, 2): "patdist",
        }
        for bc, sp in self.special.items():
            by[bc]["special"] = sp
        for s in self.slides:
            w, h = self.dims(s)
            if s["special"] == "mpp1":
                self.write_mask(s["file_name"], (w * MPP + PAD[0], h * MPP + PAD[1]))
            elif s["special"] not in ("nomask", "late", "byname", "patmask", "patamb", "patdist"):
                self.write_mask(s["file_name"], (w * MPP / 1.5 + PAD[0], h * MPP / 1.5 + PAD[1]) if s["special"] != "badmask" else (2000, 1600))
        s = by[barcode("AA", 8)]
        self.write_mask(f"{s['barcode']}.svs", (1000 + PAD[0], 800 + PAD[1]))  # UUID のない名前
        self.write_mask("TCGA-AA-0010.svs", (1000 + PAD[0], 800 + PAD[1]))  # 患者 ID だけの名前
        self.write_mask("TCGA-AA-0020.svs", (1000 + PAD[0], 800 + PAD[1]))
        self.write_mask("TCGA-AA-0020 (1).svs", (1000 + PAD[0], 800 + PAD[1]))
        w2, h2 = self.dims(by[barcode("AA", 30, 2)])
        self.write_mask("TCGA-AA-0030.svs", (w2 * MPP / 1.5 + PAD[0], h2 * MPP / 1.5 + PAD[1]))  # 枝番の順は DX の順とは逆
        self.write_mask("TCGA-AA-0030 (1).svs", (1000 + PAD[0], 800 + PAD[1]))

    @staticmethod
    def dims(s):
        """スライドのレベル 0 の大きさ．AA-0030 の DX2 だけ別の大きさ．"""
        return (W + 900, H + 300) if (s["patient"] == "TCGA-AA-0030" and s["barcode"].endswith("DX2")) else (W, H)

    def write_mask(self, file_name, size):
        d = self.masks / "AA" / "mask_qc"
        d.mkdir(parents=True, exist_ok=True)
        Image.new("L", (int(size[0]), int(size[1]))).save(d / f"{file_name}_mask.png")

    # ---- 取得元の作り物
    def hit(self, s):
        tss = s["patient"].split("-")[1]
        return {
            "id": s["file_id"],
            "file_id": s["file_id"],
            "file_name": s["file_name"],
            "file_size": 1_000_000,
            "md5sum": "0" * 32,
            "cases": [
                {
                    "submitter_id": s["patient"],
                    "project": {"project_id": s["project"]},
                    "primary_site": "Lung",
                    "disease_type": "Adenomas",
                    "tissue_source_site": {"code": tss, "name": None if s["special"] == "meta" else "Some Hospital"},
                    "diagnoses": [{"primary_diagnosis": "Not Reported"}, {"primary_diagnosis": "Adenocarcinoma, NOS", "age_at_diagnosis": 20000}],
                    "demographic": {"race": "white"},
                }
            ],
        }

    def sources(self):
        calls = {"query": 0, "probe": 0}

        def query(projects):
            calls["query"] += 1
            hits = [self.hit(s) for s in self.slides if projects is None or s["project"] in projects]
            return {"hits": hits, "total": len(hits), "data_release": "Data Release X"}

        def probe(file_ids):
            calls["probe"] += 1
            out = {}
            by_id = {s["file_id"]: s for s in self.slides}
            for fid in file_ids:
                sp = by_id[fid]["special"]
                if sp == "hdrfail":
                    out[fid] = {"file_id": fid, "ok": False, "error": "NetworkError: down"}
                    continue
                w, h = self.dims(by_id[fid])
                out[fid] = {
                    "file_id": fid, "ok": True, "tiff": "classic", "width": w, "height": h, "compression": 7,
                    "app_mag": 20.0, "mpp": None if sp == "nompp" else MPP, "scanscope_id": "SS1", "scan_date": "01/02/03",
                }
            return out

        series_rows, inst_rows = [], []
        for s in self.slides:
            if s["special"] == "gdc":
                continue
            copies = 2 if s["special"] == "ambig" else 1
            for c in range(copies):
                uid = f"ser-{s['file_id']}-{c}"
                dims = (W, H + 1) if s["special"] == "dimsbad" else self.dims(s)
                series_rows.append(
                    {"series_uid": uid, "series_uuid": f"uuid-{uid}", "collection_id": "tcga_x", "patient_id": s["patient"], "barcode": s["barcode"],
                     "size_mb": 1.0, "n_instances": 3, "width": dims[0], "height": dims[1], "pixel_spacing_um": 0.5}
                )
                for j, (kind, w, size) in enumerate((("volume", dims[0], 700), ("volume", dims[0] // 4, 100), ("thumbnail", 64, 5))):
                    inst_rows.append(
                        {"series_uid": uid, "sop_instance_uid": f"sop-{uid}-{j}", "instance_uuid": f"inst-{uid}-{j}", "instance_size": size, "kind": kind,
                         "width": w, "height": w * 4 // 5, "pixel_spacing_um": 0.5 * dims[0] / w, "transfer_syntax": "1.2.840.10008.1.2.4.50"}
                    )
        series = pd.DataFrame(series_rows)
        instances = pd.DataFrame(inst_rows)

        def idc_instances(uids):
            return instances[instances["series_uid"].isin(uids)].reset_index(drop=True)

        tss = {"AA": {"source_site": "Table Hospital A", "study_name": "x", "bcr": "y"}, "BB": {"source_site": "Table Hospital B", "study_name": "x", "bcr": "y"}}
        src = manifest.Sources(query=query, tss=lambda: tss, probe=probe, idc_series=lambda: series, idc_instances=idc_instances)
        return src, calls


def make_ws(world):
    cfg = load_config([DEFAULT_CONFIG], auto_local=False)
    return Workspace(root=world.tmp / "work", cfg=cfg, masks_dir=world.masks)
