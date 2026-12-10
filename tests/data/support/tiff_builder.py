"""テスト用に，最小の TIFF（古典・BigTIFF，どちらのバイト順も）を組み立てる．"""

from __future__ import annotations

import io
import struct

APERIO = (
    "Aperio Image Library v11.2.1 \r\n46000x32914 [0,100 46000x32814] (256x256) JPEG/RGB Q=30"
    "|AppMag = 40|StripeWidth = 2040|ScanScope ID = SS1234|Filename = secret-name|Date = 12/29/09"
    "|Time = 09:59:15|User = 00000000-1111-2222-3333-444444444444|MPP = 0.2520|Left = 25.69"
)


def build_tiff(
    *,
    big: bool = False,
    byte_order: str = "<",
    description: str = APERIO,
    width: int = 46000,
    height: int = 32914,
    compression: int | None = 7,
    ifd_offset_padding: int = 0,
    width_as_long: bool = True,
) -> bytes:
    """IFD0 に ImageWidth(256)，ImageLength(257)，Compression(259)，ImageDescription(270) を持つ TIFF を返す．

    ``ifd_offset_padding`` を増やすと IFD が先頭から離れる（末尾側に IFD を持つ SVS を模す）．
    説明文は，インラインに入らない長さのときは IFD の直後に置く．
    """
    bo = byte_order
    header_size = 16 if big else 8
    ifd_offset = header_size + ifd_offset_padding
    desc = description.encode("latin-1") + b"\x00"
    entries = []  # (tag, type, count, value_bytes または out-of-line データ)
    inline_size = 8 if big else 4

    def scalar(value: int, long_type: bool) -> tuple[int, int, bytes]:
        if long_type:
            fmt, typ = (("Q", 16) if big else ("I", 4))
            return typ, 1, struct.pack(bo + fmt, value).ljust(inline_size, b"\x00")
        return 3, 1, struct.pack(bo + "H", value).ljust(inline_size, b"\x00")

    t, c, v = scalar(width, width_as_long)
    entries.append((256, t, c, v))
    t, c, v = scalar(height, width_as_long)
    entries.append((257, t, c, v))
    if compression is not None:
        t, c, v = scalar(compression, False)
        entries.append((259, t, c, v))
    entries.append((270, 2, len(desc), desc))
    entries.sort(key=lambda e: e[0])

    entry_size = 20 if big else 12
    count_size = 8 if big else 2
    next_ptr = 8 if big else 4
    data_start = ifd_offset + count_size + len(entries) * entry_size + next_ptr
    out_of_line = b""
    packed = b""
    for tag, typ, count, value in entries:
        if typ == 2 and len(value) > inline_size:
            off = data_start + len(out_of_line)
            out_of_line += value
            val = struct.pack(bo + ("Q" if big else "I"), off)
        else:
            val = value.ljust(inline_size, b"\x00")
        packed += struct.pack(bo + ("HHQ" if big else "HHI"), tag, typ, count) + val.ljust(inline_size, b"\x00")

    mark = b"II" if bo == "<" else b"MM"
    if big:
        header = mark + struct.pack(bo + "HHHQ", 43, 8, 0, ifd_offset)
    else:
        header = mark + struct.pack(bo + "HI", 42, ifd_offset)
    ifd = struct.pack(bo + ("Q" if big else "H"), len(entries)) + packed + struct.pack(bo + ("Q" if big else "I"), 0)
    return header + b"\x00" * ifd_offset_padding + ifd + out_of_line + b"\x00" * 1024


# --------------------------------------------------------------------------- OpenSlide で開ける最小の SVS


def synth_tissue_image(width: int, height: int, seed: int = 0, radius: float = 0.35):
    """白い背景に，ピンクの楕円（組織）がある画像．組織の画素にはノイズを乗せる．``radius`` は楕円の半径（幅・高さに対する割合）．"""
    import numpy as np
    from PIL import Image

    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:height, 0:width]
    img = np.full((height, width, 3), 255, np.uint8)
    inside = ((xx - width * 0.5) / (width * radius)) ** 2 + ((yy - height * 0.5) / (height * radius)) ** 2 < 1
    img[inside] = (225, 140, 185)
    noise = rng.integers(-18, 18, size=(height, width, 1)).astype(np.int16)
    img = np.clip(img.astype(np.int16) + noise * inside[..., None], 0, 255).astype(np.uint8)
    return Image.fromarray(img, "RGB")


def blocky_image(width: int, height: int, block: int = 16, seed: int = 0):
    """``block`` px 四方ごとにランダムな色を持つ画像．どの位置の部分も他と違うので，読み出した場所のずれを画素の一致で測れる（位置を符号化したテクスチャ）．"""
    import numpy as np
    from PIL import Image

    rng = np.random.default_rng(seed)
    cells = rng.integers(0, 256, size=(-(-height // block), -(-width // block), 3), dtype=np.uint8)
    arr = np.repeat(np.repeat(cells, block, axis=0), block, axis=1)[:height, :width]
    return Image.fromarray(arr, "RGB")


def build_tiled_svs(
    levels, *, tile: int = 256, mpp: float | None = 0.25, quality: int = 90, extra_description: str = "", subsampling: int = 2
) -> bytes:
    """``levels``（PIL の RGB 画像．レベル 0 が先頭）から，JPEG タイルの Aperio 風 SVS（古典 TIFF，リトルエンディアン）を組み立てる．

    OpenSlide が ``aperio`` として開き，``level_dimensions`` と ``read_region`` が使える．``mpp`` が None なら説明文に MPP を書かない．
    ``subsampling`` はタイルの JPEG のクロマの間引き（PIL の値．2 が 4:2:0，0 が 4:4:4）．
    """
    from PIL import Image

    bo = "<"
    out = bytearray(b"II" + struct.pack(bo + "HI", 42, 0))  # 先頭の IFD の位置は最後に書き込む
    tiles_info = []
    for img in levels:
        w, h = img.size
        nx, ny = -(-w // tile), -(-h // tile)
        offs, cnts = [], []
        for ty in range(ny):
            for tx in range(nx):
                t = Image.new("RGB", (tile, tile), (255, 255, 255))
                t.paste(img.crop((tx * tile, ty * tile, (tx + 1) * tile, (ty + 1) * tile)), (0, 0))
                buf = io.BytesIO()
                t.save(buf, "JPEG", quality=quality, subsampling=subsampling)
                data = buf.getvalue()
                if len(out) % 2:
                    out += b"\0"
                offs.append(len(out))
                cnts.append(len(data))
                out += data
        tiles_info.append((w, h, offs, cnts))
    w0, h0 = levels[0].size
    mpp_text = f"|MPP = {mpp:.4f}" if mpp is not None else ""
    ifd_offsets = []

    def out_of_line(data: bytes) -> int:
        if len(out) % 2:
            out.extend(b"\0")
        pos = len(out)
        out.extend(data)
        return pos

    for li, (w, h, offs, cnts) in enumerate(tiles_info):
        if li == 0:
            desc = (
                f"Aperio Image Library v11.2.1 \r\n{w0}x{h0} [0,0 {w0}x{h0}] ({tile}x{tile}) JPEG/RGB Q={quality}"
                f"|AppMag = 40{mpp_text}|ScanScope ID = SS0001|Date = 01/02/13|Time = 10:11:12{extra_description}"
            )
        else:
            desc = f"Aperio Image Library v11.2.1 \r\n{w0}x{h0} -> {w}x{h} - |AppMag = 40{mpp_text}"
        descb = desc.encode("latin-1") + b"\0"
        n = len(offs)
        bps = out_of_line(struct.pack(bo + "HHH", 8, 8, 8))
        desc_pos = out_of_line(descb)
        to = out_of_line(struct.pack(bo + f"{n}I", *offs)) if n > 1 else offs[0]
        tc = out_of_line(struct.pack(bo + f"{n}I", *cnts)) if n > 1 else cnts[0]
        SHORT, LONG, ASCII = 3, 4, 2
        entries = [
            (254, LONG, 1, 0 if li == 0 else 1), (256, LONG, 1, w), (257, LONG, 1, h), (258, SHORT, 3, bps), (259, SHORT, 1, 7),
            (262, SHORT, 1, 6), (270, ASCII, len(descb), desc_pos), (277, SHORT, 1, 3), (284, SHORT, 1, 1), (322, LONG, 1, tile),
            (323, LONG, 1, tile), (324, LONG, n, to), (325, LONG, n, tc), (530, SHORT, 2, struct.pack(bo + "HH", 2, 2)),
        ]
        entries.sort(key=lambda e: e[0])
        if len(out) % 2:
            out.extend(b"\0")
        ifd_offsets.append(len(out))
        body = struct.pack(bo + "H", len(entries))
        for tag, typ, count, val in entries:
            if isinstance(val, bytes):
                v = val.ljust(4, b"\0")
            elif typ == SHORT and count == 1:
                v = struct.pack(bo + "H", val).ljust(4, b"\0")
            else:
                v = struct.pack(bo + "I", val)
            body += struct.pack(bo + "HHI", tag, typ, count) + v
        out.extend(body + struct.pack(bo + "I", 0))
    struct.pack_into(bo + "I", out, 4, ifd_offsets[0])
    for i, off in enumerate(ifd_offsets):
        nxt = ifd_offsets[i + 1] if i + 1 < len(ifd_offsets) else 0
        n_entries = struct.unpack_from(bo + "H", out, off)[0]
        struct.pack_into(bo + "I", out, off + 2 + n_entries * 12, nxt)
    return bytes(out)


def build_pyramid_svs(
    width: int, height: int, *, mpp: float | None = 0.25, seed: int = 0, factors=(1, 4, 16), tile: int = 256, quality: int = 90,
    subsampling: int = 2, base=None,
):
    """合成の組織画像（``base`` があればそれ）から，``factors`` の縮小率のレベルを持つ SVS を作る．戻り値は (バイト列, レベル 0 の画像)．

    レベルの大きさは ``幅 // 縮小率``（切り捨て）．幅が縮小率で割り切れないと，OpenSlide の縮小率（幅と高さの比の平均）は縮小率より少し大きくなる．
    """
    from PIL import Image

    if base is None:
        base = synth_tissue_image(width, height, seed)
    levels = [base if f == 1 else base.resize((max(1, width // f), max(1, height // f)), Image.LANCZOS) for f in factors]
    return build_tiled_svs(levels, tile=tile, mpp=mpp, quality=quality, subsampling=subsampling), base
