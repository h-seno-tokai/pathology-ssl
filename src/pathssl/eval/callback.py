"""学習中の評価（学習のエンジンが呼ぶ口）: 固定したタイルの評価（``pathssl.eval.probe.Probe``）と，症例のラベル・細胞核の
種類・SegPath の評価（``pathssl.eval.label_probe``）．

学習のエンジンは，読み出しを準備した後に ``setup()``（main の GPU だけ）を，1 回の更新の後に ``after_step(step)`` を呼ぶだけ．
評価に渡す backbone はエンジンの ``_probe_backbone()``（手法が決める．with で使う）．間隔はエンジンの ``probe_every``，
``probe_iters_every``，``probe_extra_every``（更新の回数）．値はエンジンの記録（``rec.write_scalars``）に書き，同じ値を
結果の形（``pathssl.eval.results``，mode light）で ``<出力>/results.jsonl`` にも足す．
"""

from __future__ import annotations

import time
from pathlib import Path

from pathssl.eval.probe import Probe


def fixed_tile_probe(cfg: dict, device) -> Probe | None:
    """固定したタイルの評価（paths.probe．ファイルがなければ None）．"""
    probe = (cfg.get("paths") or {}).get("probe")
    if not (probe and Path(probe).is_file()):
        return None
    mmap = bool((cfg.get("probe_extra") or {}).get("mmap"))
    return Probe(Path(probe), device, mmap=mmap) if mmap else Probe(Path(probe), device)


def extra_probes(cfg: dict, device) -> list:
    """症例のラベル（paths.probe_labels），細胞核の種類（probe_nuclei），SegPath（probe_segpath．1 つのファイルか課題ごとの
    ファイルの列）の評価（与えたものだけ．値は課題の表 ``TASKS`` の軽い評価の値を ``probe_extra`` が上書きする）．"""
    from pathssl.eval.label_probe import LabelProbe, NucleusProbe, SegPathProbe
    from pathssl.eval.tasks import TASKS

    paths = cfg.get("paths") or {}
    pe = cfg.get("probe_extra") or {}
    mm = {"mmap": True} if pe.get("mmap") else {}  # 与えたときだけ渡す（既定の呼び方を変えない）
    out: list = []
    if paths.get("probe_labels"):
        light = TASKS["case_label"].light
        out.append(LabelProbe(Path(paths["probe_labels"]).expanduser(), device,
                              sizes=pe.get("label_sizes") or light["sizes"],
                              case_k=int(pe.get("case_k") or light["case_k"]),
                              per_group=pe.get("label_per_group"),
                              mag=pe.get("label_mag") or light["mag"], tasks=light["tasks"], **mm))
    if paths.get("probe_nuclei"):
        light = TASKS["nuclei_types"].light
        out.append(NucleusProbe(
            Path(paths["probe_nuclei"]).expanduser(), pe.get("nuclei_folds") or [], device,
            size=int(pe.get("nuclei_size") or light["size"]), n_crops=int(pe.get("nuclei_n_crops") or light["n_crops"]),
            dihedral=pe.get("nuclei_dihedral") or light["dihedral"],
            n_pixels=int(pe.get("nuclei_n_pixels") or light["n_pixels"]), c=pe.get("nuclei_c") or light["c"],
            inner=int(light["inner"])))
    sp = paths.get("probe_segpath")
    if sp:
        light = TASKS["segpath"].light
        kw = dict(c=pe.get("segpath_c") or light["c"], batch=int(pe.get("segpath_batch") or light["batch"]),
                  max_iter=int(pe.get("segpath_max_iter") or light["max_iter"]), **mm)
        if isinstance(sp, str):  # 1 つの課題（名前は probe_extra.segpath_name）
            out.append(SegPathProbe(Path(sp).expanduser(), device, name=pe.get("segpath_name") or light["name"], **kw))
        else:  # 課題ごとのファイルの列（名前はファイルの課題から．pathssl.eval.label_probe.SEGPATH_NAMES）
            out += [SegPathProbe(Path(f).expanduser(), device, name=None, **kw) for f in sp]
    return out


def run_extra_probes(probes: list, backbone) -> dict[str, float]:
    """``extra_probes`` の評価を順に回す（SegPath の課題が 2 つ以上なら評価用の Dice の平均
    ``probe_extra/segpath_mean/dice`` も．かかった時間 ``probe_extra/seconds``）．"""
    out: dict[str, float] = {}
    t0 = time.time()
    for p in probes:
        out.update(p.evaluate(backbone))
    dice = [v for k, v in out.items() if k.startswith("probe_extra/segpath_") and k.endswith("/dice")]
    if len(dice) > 1:
        out["probe_extra/segpath_mean/dice"] = sum(dice) / len(dice)
    out["probe_extra/seconds"] = time.time() - t0
    return out


class TrainingEval:
    def __init__(self, engine):
        self.engine = engine
        self.probe: Probe | None = None
        self.extra_probes: list = []  # LabelProbe，NucleusProbe，SegPathProbe
        self._commit: str | None = None

    # ------------------------------------------------------------------ 準備

    def setup(self) -> None:
        """固定したタイルの評価（paths.probe．ファイルがあれば）と，ほかの評価（``extra_probes``．ファイルがなければ止める）
        を作る．"""
        self.probe = fixed_tile_probe(self.engine.cfg, self.engine.device)
        self.init_extra_probes()

    def init_extra_probes(self) -> None:
        self.extra_probes += extra_probes(self.engine.cfg, self.engine.device)

    # ------------------------------------------------------------------ 1 回の更新の後

    def after_step(self, step: int) -> None:
        e = self.engine
        if self.probe is not None and step % e.probe_every == 0:
            rd_iters = None
            # 反復回数ごとの評価は，途中の評価の何回かに 1 回（間隔が割り切れなくても，およそ probe_iters_every ごと）
            every = max(1, round(e.probe_iters_every / e.probe_every))
            if e.spec.recurrent is not None and (step // e.probe_every) % every == 0:
                rd_iters = list(range(1, 7))
            with e._probe_backbone() as bb:
                out = self.probe.evaluate(bb, step, e.rec, rd_iters)
            self._results(step, out)
        if self.extra_probes and step % e.probe_extra_every == 0:
            self.evaluate_extra_probes(step)

    def evaluate_extra_probes(self, step: int) -> None:
        e = self.engine
        was = e.teacher.training
        with e._probe_backbone() as bb:
            bb_was = bb.training
            bb.eval()
            out = run_extra_probes(self.extra_probes, bb)
            bb.train(bb_was)
        e.teacher.train(was)
        e.rec.write_scalars(step, out)
        self._results(step, out)

    def _results(self, step: int, out: dict[str, float]) -> None:
        """記録した値を結果の形で ``<出力>/results.jsonl`` に足す（main の GPU だけ）．"""
        from pathssl.eval.results import light_rows, write_results

        e = self.engine
        if not e.main:
            return
        if self._commit is None:
            from pathssl.provenance import code_commit

            self._commit = code_commit()
        rows = light_rows(out, model=e.cfg.get("name") or "", checkpoint=f"step {step}", seed=e.seed,
                          commit=self._commit, samples=step * e.batch)
        write_results(e.run_dir / "results.jsonl", rows)
