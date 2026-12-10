"""JEPA の系統の手法（CAPI 型，I-JEPA）が共有する口: 隠し方の宣言（``METHOD_MASKS``），独立の写真の揺らぎ，
正則化（SACReg，Gram anchoring）の値の読み出し，1 回の更新の記録（``record_jepa``）．

設定の値は手法の節（``ssl.method`` と同じ名前の ``ca``，``ijepa``）から読む．

以下は手法ごとの流れの説明．

``ssl.method`` ごとの 1 ステップ（入力はタイルから大きいクロップと同じ切り出しで作る 224 の 1 枚 ``t_img``（目標を作る側）と
``view``（student の側）．既定では目標を作る側に色の拡張をかけず，``color_context`` なら student の側にだけ色の揺らぎと
グレースケール化をかける．``indep_aug``（capi と ijepa）なら両方に同じクロップのまま独立の写真の揺らぎをかけ，``t_img`` は
揺らいだ画像になる．そのとき target encoder の出力，クラスタリングと Sinkhorn-Knopp，MoE の振り分けの記録，Gram anchoring の錨の入力，
target encoder の出力で測る見張りの値（collapse/*）も，揺らいだ ``t_img`` で計算する）:

- ``ijepa``（I-JEPA ＋ V-JEPA 2.1 の深い層の監督）: multi-block で隠す．student は context のパッチだけを処理し，
  predictor が目標の位置の target encoder（student の EMA）の ``ijepa.layers`` のブロックの出力を予測する（二乗誤差）．
- ``capi``（CAPI）: 逆ブロック＋roll で隠し，target encoder のパッチの出力のクラスタ（位置の組ごとの Sinkhorn）への割り当てを，
  cross-attention の predictor が隠した位置ごとに予測する（交差エントロピー）．損失はこの予測とクラスタリングの 2 つだけで，
  CLS を学習する項を持たない（CLS のトークンは register と同じく，損失のかからない作業用のトークンになる．CAPI の形の
  backbone は CLS を持たない）．
  predictor も EMA で target の側に写して ``teacher`` に保存し，評価では画像全体の表現をその最初のブロックで束ねる
  （readout ``pred``．``pathssl.eval.features.load_teacher``）．
  1 回の更新では，まず target encoder に勾配を蓄積する全回の画像を通して出力を保存し，Sinkhorn-Knopp を 1 回の更新の全画像
  （データ並列では全 GPU）でかけて割り当てを作ってから，student の forward と backward を回ごとに行う．位置の組（``ca.sk_groups``．
  null なら位置ごと）は更新ごとに乱数で決め直し，全画像・全 GPU で同じにする．

``capi`` は，student の見えるパッチの出力に SACReg（λ-JEPA．``reg.sac.weight`` × R）をかけられる．標本は ``reg.sac.mode``
で選ぶ（どちらも最後の正規化の後．CLS と register は含めない）:

- ``image``（既定）: 画像ごとの平均 h（(B, D)）．
- ``token``: 画像ごとに見せたパッチから無作為に ``reg.sac.tokens_per_image`` 個を選んだトークン（(B·t, D)）．
  画像ごとの平均にかけると，最後の RMSNorm が重みを持たない CAPI の形の backbone ではトークンのノルムの 2 乗が D にそろうので，
  最適解 Σ_h = I（tr Σ_h = D）は同じ画像のパッチがすべて同じときにしか満たせない（画像ごとの平均にかけた学習では，同じ
  画像の中の cos が 0.90 に張り付き，細胞核の種類の線形の評価が乱数のモデル並みになった）．λ-JEPA は CLS の view の中心にかけ，
  パッチへの拡張を将来の課題としている．トークンにかければ tr Σ = D はトークンのエネルギーと一致し，画像の間と中への
  配分は CAPI の損失に任せたまま，全トークンに共通の成分（μ）を罰せる．

R は 1 回の forward の全 GPU の標本を勾配つきで集め，更新ごとに引き直す d × ``reg.sac.dim`` の無作為な正規直交の射影
（全 GPU で同じ）の上で，float32 で計算する（``pathssl.ssl.sacreg_loss``）．teacher にはかけない（EMA で伝わる）．
``reg.sac.layers`` に中ほどのブロックを与えると，そのブロックの直後の見せたパッチ（重みなしの RMSNorm で正規化）にも，
最後の出力と同じ位置の標本・同じ射影・同じ重みで R をかける（sac_mode token だけ）．最後の出力にだけかけると，中ほどの
ブロックで全トークンに共通の成分が育つことがあった（ViT-S/8 のブロック 8 で，50M から 145M サンプルの間に共通の成分の
エネルギーが 94 から 241）．

``capi`` は Gram anchoring（DINOv3，arXiv:2508.10104 の 4 節）もかけられる（``reg.gram.weight``）．固定した錨の teacher
（``reg.gram.anchor`` の ``teacher_*.pt`` の backbone．勾配なし）に隠さない同じ画像を通し，student の見せたパッチと同じ
位置を取り出して，画像ごとに L2 で正規化したパッチどうしの内積の行列（中心化しない Gram）の差の 2 乗を (1/K²) で平均する
（DINOv3 は和．student の encoder は見せたパッチしか出さないので，その位置の組で作る）．重みは ``reg.gram.start`` サンプル
から ``reg.gram.warmup`` サンプルで 0 から上げる．錨は入れ替えず，高解像度の錨（DINOv3 の HRef）も使わない．

``ijepa`` は，student の CLS から目標の側の画像全体のパッチの平均を予測する項を足し，その予測に VICReg の分散と
共分散の項をかける．C-JEPA と同じく student の見えるパッチの
出力の画像ごとの平均にも VICReg（分散・共分散・target encoder の画像全体の平均に近づける項）をかけられる（``reg.vicreg.ctx_*_weight``）．
MoE の負荷の扱いは DINO の学習と同じ．
保存する ``teacher`` は ``backbone.*`` のキーを持つので，評価と下流タスクのコマンドがそのまま読める．
"""

from __future__ import annotations

import numpy as np

from pathssl.methods.base import Method
from pathssl.masking import make_masks, mask_args, n_pred
from pathssl.methods.jepa_parts import METHOD_MASKS, record_jepa
from pathssl.train.augment import PhotoSpec


def photo_spec(j: dict, method: str) -> PhotoSpec | None:
    """独立の写真の揺らぎ（``indep_aug``．なければ None）と組の検査．"""
    ia = j.get("indep_aug")
    photo = None if ia is None else PhotoSpec(**{k: tuple(v) if isinstance(v, list) else v for k, v in ia.items()})
    if photo is not None and bool(j.get("color_context")):
        raise ValueError("indep_aug と color_context は併用しない（どちらか一方）")
    if photo is not None and method not in ("capi", "ijepa"):
        raise ValueError(f"indep_aug は ca と ijepa だけ（{method}）")
    return photo


class JepaFamily(Method):
    """JEPA の系統の手法の共通の部分．``ssl_method`` は設定の ``ssl.method`` の値．"""

    ssl_method = ""
    supports_accum = True
    ddp_find_unused = True  # backbone の隠し用のトークン（iBOT 用）は使わないので，使われないパラメータを許す

    @property
    def section(self) -> dict:
        """設定の手法の節（``ca``，``ijepa``．手法の名前と同じ）．"""
        return self.engine.cfg[self.name]

    @property
    def mask_needs(self) -> tuple[str, ...]:
        return METHOD_MASKS[self.ssl_method][1]

    def mask_kind(self) -> tuple[str, dict]:
        """隠し方の名前と生成器の引数: 設定の ``mask``（``kind`` と引数）．``kind`` が無ければ手法の既定（``METHOD_MASKS``）．"""
        m = self.engine.cfg.get("mask") or {}
        name = m.get("kind") or METHOD_MASKS[self.ssl_method][0]
        return name, mask_args(name, m)

    query_default: tuple[str, str] | None = None  # CAPI 型だけ: 予測する位置の選び方と予測する数の式の既定

    def query_rule(self) -> tuple[str, str, float]:
        """予測する位置の選び方，予測する数の式（設定の ``query.select``，``query.count``．無ければ手法の既定）と，
        隠した位置のうち予測する割合（``query.ratio``）．"""
        q = self.engine.cfg.get("query") or {}
        sel, rule = self.query_default
        return q.get("select") or sel, q.get("count") or rule, float(q["ratio"])

    def query_base(self) -> str:
        """予測する数の基にする位置の数（設定の ``query.base``）: ``hidden`` は隠した位置の数（既定．CAPI の公開コード），
        ``total`` は全体の位置の数（grid²．隠し方と割合によらず予測の数をそろえる）．"""
        return (self.engine.cfg.get("query") or {}).get("base") or "hidden"

    def query_count(self, n_hidden: int) -> int:
        """1 画像で予測する位置の数．``query.base`` が hidden なら n_pred(式, 隠した数, 割合)，total なら
        n_pred(式, grid², 割合)（隠した数を超えたら止める）．"""
        sel, rule, ratio = self.query_rule()
        if self.query_base() == "hidden":
            return n_pred(rule, n_hidden, ratio)
        n = n_pred(rule, self.engine.spec.grid ** 2, ratio)
        if n > n_hidden:
            raise ValueError(f"予測する数 {n}（全体の位置 {self.engine.spec.grid ** 2} の {ratio}）が隠した数 {n_hidden} を超える")
        return n

    def check_query_count(self) -> None:
        """``query.base`` が total のとき，隠し方の 1 枚の隠した数が予測する数を下回れば学習を始める前に止める
        （隠し方を専用の乱数で 1 回だけ作る．学習の乱数の流れに触れない）．"""
        if self.query_base() == "hidden" or "hid" not in self.mask_needs:
            return
        kind, kw = self.mask_kind()
        hid = make_masks(kind, kw, np.random.default_rng(0), 1, self.engine.spec.grid)["hid"]
        self.query_count(int(hid.shape[1]))

    def _photo_kw(self) -> dict:
        return {} if self.photo is None else {"photo": self.photo}

    def used_temp(self, sc):
        return None  # I-JEPA は温度を使わない（CAPI 型は手法の節の temp_teacher）

    def record(self, micro, sc, total_norm, gnorms, moe_stats, log_now) -> None:
        record_jepa(self.engine, micro, sc, total_norm, gnorms, moe_stats, log_now)

    # 正則化の値（記録と試験が読む）
    sac_weight = property(lambda self: self.sac.weight)
    sac_dim = property(lambda self: self.sac.dim)
    sac_eps = property(lambda self: self.sac.eps)
    sac_mode = property(lambda self: self.sac.mode)
    sac_tokens = property(lambda self: self.sac.tokens)
    sac_layers = property(lambda self: self.sac.layers)
    gram_weight = property(lambda self: self.gram.weight)
    gram_start = property(lambda self: self.gram.start)
    gram_warmup = property(lambda self: self.gram.warmup)
    anchor = property(lambda self: self.gram.anchor)

    def _gram_weight_at(self, step: int) -> float:
        return self.gram.weight_at(step)
