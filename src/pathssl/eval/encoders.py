"""評価するモデル（特徴を出す凍結したエンコーダ）と，評価のエンコーダの口 ``encode``．

学習中の評価（``pathssl.eval.probe``，``pathssl.eval.label_probe``），学習後の評価（``pathssl.eval.features``，``pairs``），
下流の評価（``pathssl.bench``），パッチの評価（``pathssl.patch``）は，モデルに入力を通すときに ``encode``（``Encoder`` は
その上の推論の設定）だけを使う．入力は ImageNet の平均と標準偏差で標準化したもの．

設定の ``models`` の 1 項目が 1 つのモデルで，推論の設定ごとに「タグ」を作る．

- 本研究のモデル: ``ckpt``（``teacher_*.pt``）があればその teacher の backbone（``model`` があれば構成をそれで上書きする．
  例: ``{readout: mean}``），なければ ``preset`` と ``model``（構成の上書き）の構成を ``torch.manual_seed(0)`` の後に作ったもの
  （重みが乱数のままのモデル）．自動混合精度の型は ``pathssl.amp``（bfloat16 を持つ GPU では bfloat16，持たなければ float16）．
- 反復回数を変えられるモデル（Recurrent Depth）: ``iters`` の回数ごとにタグ ``<名前>_r<回数>`` を作る．
- 推論に乱数を含むモデル（Recurrent Depth の初期状態）: バッチ b（0 から数える）の前に，乱数の生成器を入力の device の
  ``torch.Generator`` の ``manual_seed(b + offset)`` で作り直す．``seed_offsets`` の offset ごとにタグを作る（0 以外は
  ``_s<offset>`` を付ける）．
- ``kind: virchow2``: timm の ``hf-hub:paige-ai/Virchow2``（``mlp_layer=SwiGLUPacked``，``act_layer=SiLU``）．float16 の自動混合精度で
  計算する．出力のトークンは，0 番が CLS，1〜4 番が register，5 番以降が 16×16 のパッチ．重みはキャッシュ（``HF_HUB_CACHE``）から
  オフライン（``HF_HUB_OFFLINE=1``）で読む．
- ``kind: uni2h``: timm の ``vit_giant_patch14_224`` をモデルカードの引数（patch 14，depth 24，heads 24，embed 1536，
  ``mlp_ratio=2.66667*2``，``mlp_layer=SwiGLUPacked``，``act_layer=SiLU``，``reg_tokens=8``，``no_embed_class=True``，
  ``init_values=1e-5``）で作り，``MahmoodLab/UNI2-h`` の ``pytorch_model.bin`` をキャッシュからオフラインで strict に読む．
  float16 の自動混合精度で計算する．出力のトークンは，0 番が CLS，1〜8 番が register，9 番以降が 16×16 のパッチ．
- ``kind: kaiko_vits16``: kaiko.ai の ViT-S/16（arXiv 2404.15217．GitHub の ``kaiko-ai/towards_large_pathology_fms`` の
  torch.hub の ``vits16``）．hubconf と同じく timm の ``vit_small_patch16_224``（``num_classes=0``，``dynamic_img_size=True``）を作り，
  リリース 0.0.1 の ``vits16.pth`` を ``weights``（既定は ``torch.hub.get_dir()/checkpoints/vits16.pth``）から strict に読む
  （ネットワークに出ない．SHA-256 を確かめる）．入力は平均・標準偏差 0.5 で標準化し直す（ImageNet の標準化を戻してから）．
  float32 で計算する（自動混合精度を使わない）．出力のトークンは，0 番が CLS，1 番以降が 14×14 のパッチ（register なし）．
  hub のモデルの出力（``global_pool="token"``）は CLS で，eva の設定でも特徴の次元は 384（CLS だけ）．

出力は ``{"cls": (B, D), "reg": (B, R, D), "patch": (B, N, D)}``（float32）．いずれも最後の LayerNorm の後の値．
スライド・症例・タイルの単位の課題の読み出しは CLS（Virchow2 も CLS だけ），局所の課題はパッチトークン（``pathssl.eval.tasks``）．
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch
from torch import Tensor, nn

from pathssl.amp import autocast, check_finite
from pathssl.backbone import build_vit, spec_from_dict

VIRCHOW2 = "hf-hub:paige-ai/Virchow2"
VIRCHOW2_REGISTERS = 4
UNI2H_REPO = "MahmoodLab/UNI2-h"
UNI2H_REGISTERS = 8
KAIKO_VITS16_URL = "https://github.com/kaiko-ai/towards_large_pathology_fms/releases/download/0.0.1/vits16.pth"
KAIKO_VITS16_SHA256 = "4a117a8138420036ef2319122c8cdc5f7c43ef3f621960a62770c8a920accb0e"
KAIKO_MEAN = (0.5, 0.5, 0.5)
KAIKO_STD = (0.5, 0.5, 0.5)
# timm のモデルの種類と自動混合精度の型（None は float32 のまま）
TIMM_AMP = {"virchow2": torch.float16, "uni2h": torch.float16, "kaiko_vits16": None}
TIMM_KINDS = tuple(TIMM_AMP)


class TimmTokens(nn.Module):
    """timm の ViT（register を持つ）の出力のトークンを CLS，register，パッチに分ける．

    ``mean`` と ``std`` を与えると，ImageNet の平均と標準偏差で標準化した入力を 0〜1 に戻し，それらで標準化し直す．
    """

    def __init__(self, model: nn.Module, registers: int, mean: tuple[float, ...] | None = None,
                 std: tuple[float, ...] | None = None, kind: str | None = None):
        super().__init__()
        self.model = model
        self.registers = registers
        self.kind = kind  # TIMM_KINDS の名前（``module_kind`` が読む）
        self.renorm = mean is not None
        if self.renorm:
            from pathssl.bench.images import MEAN, STD

            for k, v in (("in_mean", MEAN), ("in_std", STD), ("mean", mean), ("std", std)):
                self.register_buffer(k, torch.tensor(v, dtype=torch.float32).view(1, 3, 1, 1), persistent=False)

    def forward(self, x: Tensor) -> dict[str, Tensor]:
        if self.renorm:
            with torch.autocast(x.device.type, enabled=False):
                x = (x.float() * self.in_std + self.in_mean - self.mean) / self.std
        t = self.model.forward_features(x)
        r = self.registers
        return {"cls": t[:, 0], "reg": t[:, 1:1 + r], "patch": t[:, 1 + r:]}


def build_virchow2(pretrained: bool = True) -> TimmTokens:
    import timm
    from timm.layers import SwiGLUPacked

    m = timm.create_model(VIRCHOW2, pretrained=pretrained, mlp_layer=SwiGLUPacked, act_layer=nn.SiLU)
    return TimmTokens(m, VIRCHOW2_REGISTERS, kind="virchow2")


def build_uni2h(pretrained: bool = True) -> TimmTokens:
    import timm
    from timm.layers import SwiGLUPacked

    m = timm.create_model("vit_giant_patch14_224", pretrained=False, img_size=224, patch_size=14, depth=24, num_heads=24,
                          init_values=1e-5, embed_dim=1536, mlp_ratio=2.66667 * 2, num_classes=0, no_embed_class=True,
                          mlp_layer=SwiGLUPacked, act_layer=nn.SiLU, reg_tokens=UNI2H_REGISTERS, dynamic_img_size=True)
    if pretrained:
        from huggingface_hub import hf_hub_download

        state = torch.load(hf_hub_download(UNI2H_REPO, "pytorch_model.bin"), map_location="cpu", weights_only=True)
        m.load_state_dict(state, strict=True)
    return TimmTokens(m, UNI2H_REGISTERS, kind="uni2h")


def kaiko_vits16_model(weights: str | Path | None = None, pretrained: bool = True) -> nn.Module:
    """kaiko.ai の hubconf の ``vits16`` と同じ timm のモデル．重みは ``weights`` のファイルから strict に読む．"""
    import timm

    m = timm.create_model("vit_small_patch16_224", pretrained=False, num_classes=0, dynamic_img_size=True)
    if pretrained:
        import hashlib

        path = Path(weights) if weights else Path(torch.hub.get_dir()) / "checkpoints" / "vits16.pth"
        if not path.is_file():
            raise FileNotFoundError(f"kaiko ViT-S/16 の重みがない: {path}（{KAIKO_VITS16_URL} から取る）")
        h = hashlib.sha256()
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        if h.hexdigest() != KAIKO_VITS16_SHA256:
            raise ValueError(f"{path} の SHA-256 が違う: {h.hexdigest()}")
        state = torch.load(path, map_location="cpu", weights_only=True)
        m.load_state_dict(state, strict=True)
    return m


def build_kaiko_vits16(weights: str | Path | None = None, pretrained: bool = True) -> TimmTokens:
    return TimmTokens(kaiko_vits16_model(weights, pretrained), 0, KAIKO_MEAN, KAIKO_STD, kind="kaiko_vits16")


def build_backbone(entry: dict[str, Any], device: torch.device) -> tuple[nn.Module, str]:
    """設定の項目から (モジュール，種類) を作る．種類は ``"vit"``，``"virchow2"``，``"uni2h"``，``"kaiko_vits16"``．"""
    if entry.get("kind") == "virchow2":
        return build_virchow2().to(device).eval(), "virchow2"
    if entry.get("kind") == "uni2h":
        return build_uni2h().to(device).eval(), "uni2h"
    if entry.get("kind") == "kaiko_vits16":
        return build_kaiko_vits16(entry.get("weights")).to(device).eval(), "kaiko_vits16"
    if entry.get("kind") is not None:
        raise ValueError(f"モデル {entry.get('name')!r} の kind {entry['kind']!r} は知らない")
    if entry.get("ckpt"):
        from pathssl.eval.features import load_teacher

        vit, _ = load_teacher(Path(entry["ckpt"]), device, model=entry.get("model"))
        return vit, "vit"
    if not entry.get("preset"):
        raise ValueError(f"モデル {entry.get('name')!r} には ckpt か preset が要る")
    torch.manual_seed(0)
    vit = build_vit(spec_from_dict({**(entry.get("model") or {}), "preset": entry["preset"]}))
    return vit.to(device).eval(), "vit"


def module_kind(module: nn.Module) -> str:
    """モジュールの種類（``encode`` の ``kind``）: ``build_backbone`` が作った timm のモデルはその種類，ほかは ``"vit"``．
    学習中の評価（``pathssl.eval.probe``，``pathssl.eval.label_probe``）は，渡された backbone の種類をこれで決める．"""
    kind = getattr(module, "kind", None) if isinstance(module, TimmTokens) else None
    return kind if kind in TIMM_KINDS else "vit"


def encode(module: nn.Module, x: Tensor, *, kind: str = "vit", iters: int | None = None,
           generator: torch.Generator | None = None, check: str | None = None, **kw) -> dict:
    """評価のエンコーダの口（学習中の評価，学習後の評価，下流の評価，パッチの評価が共有する）: 標準化した入力 x を通した
    出力 ``{cls, reg, patch, ...}``（値の型は通した型のまま．本研究の backbone は ``prefix``，``coords``，``layers`` なども）．

    - 自動混合精度の型: 本研究の backbone（``kind`` が vit）は ``pathssl.amp``（bfloat16 を持つ GPU は bfloat16，持たなければ
      float16），timm の種類は ``TIMM_AMP``．
    - ``iters``（Recurrent Depth の反復回数）と ``kw``（``layers`` など）は本研究の backbone に渡す（None の iters は渡さない）．
    - ``generator``: Recurrent Depth の初期状態の乱数の生成器（与えたときだけ設定し，通した後に外す）．
    - ``check``: 与えたら，出力のテンソルが有限であることをその名前で確かめる（本研究の backbone だけ）．
    """
    if kind in TIMM_KINDS:
        dtype = TIMM_AMP[kind]
        with torch.autocast(x.device.type, dtype=dtype or torch.float16, enabled=x.is_cuda and dtype is not None):
            return module(x)
    if iters is not None:
        kw["iters"] = iters
    if generator is not None:
        module.set_state_generator(generator)
    try:
        with autocast(x.device):
            out = module(x, **kw)
    finally:
        if generator is not None:
            module.set_state_generator(None)
    if check is not None:
        for k, v in out.items():
            if isinstance(v, Tensor):
                check_finite(v, f"{check} の {k}")
    return out


@dataclass
class Tag:
    """1 つの推論の設定．"""

    name: str
    iters: int | None = None
    offset: int = 0


@dataclass
class Encoder:
    name: str
    module: nn.Module
    kind: str
    tags: list[Tag] = field(default_factory=list)

    @property
    def random(self) -> bool:
        return self.kind == "vit" and self.module.spec.recurrent is not None

    @property
    def dim(self) -> int:
        return self.module.spec.width if self.kind == "vit" else self.module.model.embed_dim

    @torch.no_grad()
    def __call__(self, x: Tensor, tag: Tag, batch_index: int) -> dict[str, Tensor]:
        """標準化した入力 (B, 3, 224, 224) の出力（float32）．``batch_index`` は乱数の種に使う（推論に乱数を含むモデルだけ）．"""
        if self.kind in TIMM_KINDS:
            out = encode(self.module, x, kind=self.kind)
        else:
            gen = torch.Generator(device=x.device).manual_seed(batch_index + tag.offset) if self.random else None
            out = encode(self.module, x, iters=tag.iters, generator=gen, check=self.name)
        return {k: v.float() for k, v in out.items()}


def make_tags(entry: dict[str, Any], recurrent: bool) -> list[Tag]:
    name = entry["name"]
    iters = list(entry.get("iters") or []) if recurrent else []
    offsets = list(entry.get("seed_offsets") or [0]) if recurrent else [0]
    out = []
    for it in iters or [None]:
        for off in offsets:
            tag = name + (f"_r{it}" if it is not None else "") + (f"_s{off}" if off else "")
            out.append(Tag(tag, it, int(off)))
    return out


def load_encoders(entries: list[dict[str, Any]], device: torch.device) -> list[Encoder]:
    out = []
    for e in entries:
        module, kind = build_backbone(e, device)
        for p in module.parameters():
            p.requires_grad_(False)
        enc = Encoder(e["name"], module, kind)
        enc.tags = make_tags(e, enc.random)
        out.append(enc)
    return out
