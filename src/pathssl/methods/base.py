"""手法の共通の形．学習のエンジン（``pathssl.train.engine.Engine``）が手法について知るのはここに挙げた口だけ．

手法は作るときにエンジンを受け取り（``self.engine``．設定，構成，装置，乱数の種，GPU の番号と数，1 回の forward の枚数，
拡張，予定，記録，MoE の口などを読む），次を受け持つ．

- ``supports_accum``，``ddp_find_unused``: 勾配の蓄積に対応するか，データ並列で使われないパラメータを許すか．
- ``supports_uneven``: バッチが GPU の数で割り切れないとき，GPU ごとの枚数を不揃いにしてよいか（手法は損失に
  エンジンの ``loss_scale``（GPU ごとの枚数 × GPU の数 / バッチ）をかけて逆伝播し，全体の画像の平均の勾配にする）．
- ``check_spec(spec)``: backbone の構成がこの手法に使えるか（作る前に確かめる）．
- ``build() -> Built``: student・teacher（EMA の対象の組）・EMA でない学習する部品を作り，optimizer の群（名前ごとの
  lr・wd の倍率）と，compile するモジュール，EMA の対象のパラメータの組，記録の群を返す．作る順は乱数の順を決める．
- ``after_build()``: optimizer を作った後の準備（Gram の錨の読み込みなど）．
- ``mask_kind()``，``mask_needs``: 読み出しのワーカーが作る隠し方の名前と引数，手法が要るバッチのキー．
- ``steps(batches, step, log_now, caps)``: 1 回の更新の forward と backward（勾配を蓄積する回の列．データ並列の no_sync は
  ``self.engine.no_sync(i, n)`` の文脈）．回ごとの記録の辞書の列を返す．caps は MoE の振り分けの記録を回ごとに写す入れ物．
- ``sync_grads()``，``after_clip(clip, step, log_now)``: optimizer の前の手法の後始末（データ並列の外の部品の勾配の平均，
  切り詰め，凍結）．
- ``after_ema()``: EMA と MoE の偏りの更新の後（全 GPU．DINO の centering など）．
- ``record(micro, sc, total_norm, gnorms, moe_stats, log_now)``: 1 回の更新の記録（記録の名前は変えない）．
- ``probe_backbone()``: 途中の評価に渡す backbone（with で使う）．
- ``teacher_state()``，``load_teacher(d)``: 保存する teacher の状態と，その読み込み．
- ``param_group_prefixes``: 記録の群（``grad/norm``，``weight/norm``）でヘッドと predictor にする名前の先頭．
- ``run_facts()``: 学習の始めに記録する手法の値．
- ``used_temp(sc)``: 記録する teacher の温度（``log.sched_record: used``．使わない手法は None）．
"""

from __future__ import annotations

import contextlib
from collections.abc import Callable
from dataclasses import dataclass, field

from torch import nn


@dataclass
class Built:
    """手法が作った部品．"""

    student: nn.Module  # 学習する網（データ並列で包む．EMA の元）
    teacher: nn.Module  # EMA の網（保存する teacher）
    compile: list[nn.Module]  # ブロックごとに compile するモジュール（blocks を持つもの）
    named: list[tuple[str, nn.Parameter]]  # optimizer に入れるパラメータ（名前つき）
    s_params: list[nn.Parameter]  # EMA の元（teacher の t_params と同じ順）
    t_params: list[nn.Parameter]
    lr_scales: dict[str, float] = field(default_factory=dict)  # 名前の先頭 → 学習率の倍率
    wd_scales: dict[str, float] = field(default_factory=dict)  # 名前の先頭 → weight decay の倍率（wd_rule capi）
    layer_scale: Callable[[str], float] | None = None  # 名前 → 学習率の倍率（層ごとの減衰）
    extra_groups: dict[str, list[nn.Parameter]] = field(default_factory=dict)  # 記録の群に足すもの


class Method:
    """手法の共通の形（既定の実装は何もしない）．"""

    name: str = ""
    supports_accum: bool = False
    supports_uneven: bool = False
    ddp_find_unused: bool = False
    mask_needs: tuple[str, ...] = ()
    # 記録の群のヘッドと predictor の名前の先頭（学習器の既定と同じ）
    param_group_prefixes: tuple[tuple[str, ...], tuple[str, ...]] = (
        ("dino.", "ibot.", "cls_head."), ("predictor.",))

    def __init__(self, engine):
        self.engine = engine

    def check_spec(self, spec) -> None:
        pass

    def build(self) -> Built:
        raise NotImplementedError

    def after_build(self) -> None:
        pass

    def mask_kind(self) -> tuple[str, dict]:
        raise NotImplementedError

    def steps(self, batches: list[dict], step: int, log_now: bool, caps: list[list]) -> list[dict]:
        raise NotImplementedError

    def sync_grads(self) -> None:
        pass

    def after_clip(self, clip: float | None, step: int, log_now: bool) -> None:
        pass

    def after_ema(self) -> None:
        pass

    def record(self, micro: list[dict], sc: dict, total_norm, gnorms: dict, moe_stats: list, log_now: bool) -> None:
        raise NotImplementedError

    def used_temp(self, sc: dict[str, float]) -> float | None:
        """記録する teacher の温度（使わない手法は None）．既定は予定の値（DINO）．"""
        return sc["temp"]

    def run_facts(self) -> dict:
        """学習の始めに記録する手法の値（run_info と標準出力．例: CAPI 型の 1 組のトークンの数 ÷ K）．"""
        return {}

    def probe_backbone(self):
        return contextlib.nullcontext(self.engine.teacher.backbone)

    def teacher_state(self) -> dict:
        return {"teacher": self.engine.teacher.state_dict()}

    def load_teacher(self, d: dict) -> None:
        self.engine.teacher.load_state_dict(d["teacher"])
