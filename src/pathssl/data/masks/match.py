"""GrandQC のマスク PNG の所在と大きさの照合（マニフェストの no_mask / mask_mismatch の判定に使う）．

マスクは ``<ディレクトリ>/mask_qc/<名前>_mask.png``（8 bit グレースケール）．名前の付け方は配布物（tar）ごとに違う．

- スライドのバーコード付き: ``<バーコード>.<UUID>.svs``（多数）．UUID の大文字小文字は揃っていない．
  先頭に ``_`` が付く，``(1)`` や `` QC`` が付く，UUID がない，バーコードの前に別の接頭辞が付く（``NCI-GDC_legacy_...``）ものもある．
- 患者 ID だけ: ``TCGA-XX-XXXX.svs``，``TCGA-XX-XXXX (1).svs``，``TCGA-XX-XXXX-0.svs``．同じ患者の複数のスライドは
  枝番で区別されるが，どのスライドかは名前からは分からない．

マスクの大きさは ``レベル 0 の大きさ × MPP0 / マスクの MPP`` にごく近い．マスクの MPP は 1.5 µm/px が多いが，
1.0 µm/px のものもある（スライドごとに，大きさが合う方を採る）．患者 ID だけの名前は，この大きさの一致で
スライドに割り当てる（複数のマスクや複数のスライドが当てはまるときは割り当てない）．
同じ名前が複数の tar に入っていることがある（内容はほぼ同じ）ので，tar 名には頼らず，パスの昇順で先のものを使う．
"""

from __future__ import annotations

import os
import re
import struct
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

MASK_SUFFIX = "_mask.png"
_PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
_PNG_IEND = b"\x00\x00\x00\x00IEND\xaeB`\x82"

_BARCODE = re.compile(r"TCGA-[A-Z0-9]{2}-[A-Z0-9]{4}-\d{2}[A-Z]-\d{2}-[A-Z0-9]+", re.IGNORECASE)
_PATIENT = re.compile(r"^_*(TCGA-[A-Z0-9]{2}-[A-Z0-9]{4})(?![A-Z0-9])", re.IGNORECASE)
_UUID = re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}", re.IGNORECASE)


# --------------------------------------------------------------------------- PNG


@dataclass(frozen=True)
class PngInfo:
    width: int
    height: int
    bit_depth: int
    color_type: int
    complete: bool  # 末尾が IEND チャンクで終わっている（展開途中の欠けを見分ける）

    @property
    def is_gray8(self) -> bool:
        return self.bit_depth == 8 and self.color_type == 0


def read_png_info(path: str | Path) -> PngInfo | None:
    """PNG の IHDR（大きさ・ビット深度・色型）と，末尾の IEND の有無を読む．PNG として読めなければ None．"""
    try:
        with open(path, "rb") as fh:
            head = fh.read(33)
            if len(head) < 33 or head[:8] != _PNG_SIGNATURE or head[12:16] != b"IHDR":
                return None
            width, height, depth, ctype = struct.unpack(">IIBB", head[16:26])
            fh.seek(0, os.SEEK_END)
            size = fh.tell()
            complete = False
            if size >= 45:
                fh.seek(-12, os.SEEK_END)
                complete = fh.read(12) == _PNG_IEND
    except OSError:
        return None
    return PngInfo(width, height, depth, ctype, complete)


# --------------------------------------------------------------------------- 索引


@dataclass(frozen=True)
class MaskFile:
    rel: str  # 置き場からの相対パス
    name: str  # ``_mask.png`` を除いた小文字の名前
    barcode: str | None  # 名前に含まれるスライドのバーコード（小文字）
    patient: str | None  # バーコードがなく患者 ID だけのときの患者 ID（小文字）
    width: int | None
    height: int | None
    usable: bool  # 完全な 8 bit グレースケールの PNG（展開途中や想定外の形式は False）


@dataclass
class MaskIndex:
    root: Path
    files: list[MaskFile] = field(default_factory=list)
    by_name: dict[str, list[MaskFile]] = field(default_factory=lambda: defaultdict(list))
    by_barcode: dict[str, list[MaskFile]] = field(default_factory=lambda: defaultdict(list))
    by_patient: dict[str, list[MaskFile]] = field(default_factory=lambda: defaultdict(list))

    @property
    def n_files(self) -> int:
        return len(self.files)

    @property
    def n_names(self) -> int:
        return len(self.by_name)

    def add(self, mf: MaskFile) -> None:
        self.files.append(mf)
        self.by_name[mf.name].append(mf)
        if mf.barcode:
            self.by_barcode[mf.barcode].append(mf)
        elif mf.patient:
            self.by_patient[mf.patient].append(mf)


def classify_name(name: str) -> tuple[str | None, str | None]:
    """マスクの名前（小文字，``_mask.png`` なし）から (バーコード, 患者 ID)．バーコードがあれば患者 ID は None．"""
    m = _BARCODE.search(name)
    if m:
        return m.group(0).lower(), None
    p = _PATIENT.match(name)
    return None, (p.group(1).lower() if p else None)


def scan_masks(masks_dir: str | Path, *, read_headers: bool = True) -> MaskIndex:
    """``masks_dir`` の下の ``*_mask.png`` をすべて数え上げる（隠しディレクトリは見ない）．各 PNG のヘッダも読む．"""
    root = Path(masks_dir)
    index = MaskIndex(root=root)
    if not root.is_dir():
        return index
    entries: list[tuple[str, str]] = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if not d.startswith("."))
        for fn in filenames:
            if fn.lower().endswith(MASK_SUFFIX):
                entries.append((os.path.relpath(os.path.join(dirpath, fn), root), fn))
    for rel, fn in sorted(entries):
        name = fn[: -len(MASK_SUFFIX)].lower()
        barcode, patient = classify_name(name)
        info = read_png_info(root / rel) if read_headers else None
        usable = bool(info and info.complete and info.is_gray8)
        index.add(MaskFile(rel, name, barcode, patient, info.width if info else None, info.height if info else None, usable))
    return index


# --------------------------------------------------------------------------- 大きさの照合


@dataclass(frozen=True)
class SizeRule:
    """マスクの大きさの許容．理論値は ``レベル 0 の大きさ × MPP0 / マスクの MPP``．

    差が ``max(tolerance_px, tolerance_rel × 理論値)`` 以内なら一致．``mpps`` はマスクの MPP の候補（µm/px）．
    実測では，マスクは理論値より 0.1% 未満（最大 39 px）だけ大きく（右・下の余白と MPP の丸めによる），
    小さくても 1 px 程度．
    """

    mpps: tuple[float, ...] = (1.5, 1.0)
    tolerance_px: int = 16
    tolerance_rel: float = 0.002


def expected_mask_size(width: int, height: int, mpp0: float, mask_mpp: float = 1.5) -> tuple[float, float]:
    """レベル 0 の大きさ（px）と MPP0 から求めたマスクの理論上の大きさ（実数）．"""
    return width * mpp0 / mask_mpp, height * mpp0 / mask_mpp


def size_error(mask_w: int, mask_h: int, width: int, height: int, mpp0: float, mask_mpp: float, rule: SizeRule) -> float | None:
    """理論値からの相対誤差（幅・高さの大きい方）．許容を超えたら None．"""
    ew, eh = expected_mask_size(width, height, mpp0, mask_mpp)
    dw, dh = abs(mask_w - ew), abs(mask_h - eh)
    if dw <= max(rule.tolerance_px, rule.tolerance_rel * ew) and dh <= max(rule.tolerance_px, rule.tolerance_rel * eh):
        return max(dw / ew, dh / eh)
    return None


def fit_mask_mpp(mask_w: int, mask_h: int, width: int, height: int, mpp0: float, rule: SizeRule = SizeRule()) -> float | None:
    """マスクの大きさに合うマスクの MPP（``rule.mpps`` のうち誤差が最小のもの）．どれも合わなければ None．"""
    best: tuple[float, float] | None = None
    for nominal in rule.mpps:
        err = size_error(mask_w, mask_h, width, height, mpp0, nominal, rule)
        if err is not None and (best is None or err < best[0]):
            best = (err, nominal)
    return best[1] if best else None


# --------------------------------------------------------------------------- スライドへの割り当て


@dataclass(frozen=True)
class SlideKey:
    """マスクの照合に使うスライドの情報．大きさと MPP は SVS ヘッダから（読めなければ None）．"""

    file_name: str
    barcode: str
    patient_id: str
    width: int | None = None
    height: int | None = None
    mpp: float | None = None

    @property
    def sized(self) -> bool:
        return self.width is not None and self.height is not None and self.mpp is not None and self.mpp > 0


@dataclass(frozen=True)
class MaskMatch:
    """照合の結果．``status``: ``ok``／``unchecked``（大きさを突き合わせられない）／``missing``／``ambiguous``（患者 ID だけの名前で
    割り当てを決められない）／``unreadable``（展開途中か想定外の形式）／``size_mismatch``．``how``: ``exact``／``barcode``／``patient``．
    """

    status: str
    file: MaskFile | None = None
    how: str = ""
    mask_mpp: float | None = None


def _uuid_of(file_name: str) -> str | None:
    m = _UUID.search(file_name)
    return m.group(0).lower() if m else None


def _first(files: Sequence[MaskFile]) -> MaskFile:
    return sorted(files, key=lambda f: f.rel)[0]


def _distinct_by_name(files: Sequence[MaskFile]) -> list[MaskFile]:
    """同じ名前（別の tar の複製）は先のパスの 1 つにまとめる．名前の昇順．"""
    by: dict[str, MaskFile] = {}
    for f in sorted(files, key=lambda f: f.rel):
        by.setdefault(f.name, f)
    return [by[k] for k in sorted(by)]


def _finish(slide: SlideKey, mf: MaskFile, how: str, rule: SizeRule) -> MaskMatch:
    """名前で決まったマスクの状態（展開の完了・大きさの一致）を判定する．"""
    if not mf.usable:
        return MaskMatch("unreadable", mf, how)
    if not slide.sized:
        return MaskMatch("unchecked", mf, how)
    nominal = fit_mask_mpp(mf.width, mf.height, slide.width, slide.height, slide.mpp, rule)
    if nominal is None:
        return MaskMatch("size_mismatch", mf, how)
    return MaskMatch("ok", mf, how, nominal)


def match_masks(index: MaskIndex, slides: Sequence[SlideKey], rule: SizeRule = SizeRule()) -> list[MaskMatch]:
    """スライドごとにマスクを探して状態を決める（結果は ``slides`` と同じ順）．

    1. 名前の完全一致（``<SVS のファイル名>_mask.png``，大文字小文字は無視）．
    2. 名前にスライドのバーコードを含むもの．バーコードが一覧で一意でなければ UUID も合うもの．複数あれば大きさが合うもの
       （同点は先のパス）．合うものがなければ先のもので ``size_mismatch``．
    3. 患者 ID だけの名前．そのスライドの大きさに合うマスクがちょうど 1 つで，そのマスクに合うスライドが同じ患者の中で
       そのスライドだけのときに割り当てる．それ以外で候補があれば ``ambiguous``，大きさが合う候補がなければ ``missing``．
    """
    barcode_counts: dict[str, int] = defaultdict(int)
    for s in slides:
        barcode_counts[s.barcode.lower()] += 1

    results: list[MaskMatch | None] = [None] * len(slides)
    pending: dict[str, list[int]] = defaultdict(list)  # 患者 ID -> 名前だけでは決まらなかったスライドの番号

    for i, s in enumerate(slides):
        exact = index.by_name.get(s.file_name.lower())
        if exact:
            results[i] = _finish(s, _first(exact), "exact", rule)
            continue
        cands = _distinct_by_name(index.by_barcode.get(s.barcode.lower(), ()))
        if cands and barcode_counts[s.barcode.lower()] > 1:
            uuid = _uuid_of(s.file_name)
            cands = [c for c in cands if uuid and uuid in c.name]
        if cands:
            chosen = cands[0]
            if len(cands) > 1 and s.sized and chosen.usable:
                fits = [(size_error(c.width, c.height, s.width, s.height, s.mpp, m, rule), c) for c in cands if c.usable for m in rule.mpps]
                fits = [(e, c) for e, c in fits if e is not None]
                if fits:
                    chosen = min(fits, key=lambda t: (t[0], t[1].rel))[1]
            results[i] = _finish(s, chosen, "barcode", rule)
            continue
        if index.by_patient.get(s.patient_id.lower()):
            pending[s.patient_id.lower()].append(i)
        else:
            results[i] = MaskMatch("missing")

    # 患者 ID だけの名前: 大きさで割り当てる
    for patient, idxs in pending.items():
        masks = _distinct_by_name(index.by_patient[patient])
        fits: dict[int, list[MaskFile]] = {}
        for i in idxs:
            s = slides[i]
            fits[i] = (
                [m for m in masks if m.usable and fit_mask_mpp(m.width, m.height, s.width, s.height, s.mpp, rule) is not None]
                if s.sized
                else []
            )
        claimed: dict[str, int] = defaultdict(int)
        for i in idxs:
            for m in fits[i]:
                claimed[m.name] += 1
        for i in idxs:
            s = slides[i]
            if len(fits[i]) == 1 and claimed[fits[i][0].name] == 1:
                results[i] = _finish(s, fits[i][0], "patient", rule)
            elif fits[i]:
                results[i] = MaskMatch("ambiguous")
            else:
                results[i] = MaskMatch("missing")
    return [r if r is not None else MaskMatch("missing") for r in results]
