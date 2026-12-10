"""領域ごとの数の回帰のヘッドと学習．

- 入力: パッチトークン (B, N, D) を (B, D, g, g) に並べ直したもの（格子は左上から行の順）．
- 構成: トークンごとの LayerNorm（eps 1e-6．重みと bias を学習する），1×1 の畳み込み（D → 256），GELU，
  3×3 の畳み込み（256 → 256，周りを 0 で埋める），GELU，3×3 の畳み込み（同），GELU，1×1 の畳み込み（256 → K），softplus，
  格子の和．各トークンが付近の数を種類ごとに出し（密度の地図），その和を領域全体の数とする．畳み込みは bias を持ち，
  初期値は PyTorch の既定．ただし最後の畳み込みの bias は，最初の予測が学習用の領域の種類ごとの平均になる値にする
  （``init_output_bias``）．
- 学習: 損失は K 個の数の絶対誤差の平均，AdamW（学習率 1e-3，weight decay 0.01），バッチ 256，30 エポック．
  学習率は 1 ステップごとにコサインで 1e-3 から 0 まで下げ，warm-up はない．学習用の領域はエポックごとに並べ替える．
  各エポックの終わりに検証用の主な指標（``pathssl.bench.metrics.normalized_mae``）を計算し，最小のエポックの重みを使う
  （同じなら早い方）．
"""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn

from pathssl.bench.metrics import median_baseline, normalized_mae


class CountHead(nn.Module):
    def __init__(self, in_dim: int, n_out: int, hidden: int = 256):
        super().__init__()
        self.norm = nn.LayerNorm(in_dim, eps=1e-6)
        self.c1 = nn.Conv2d(in_dim, hidden, 1)
        self.c2 = nn.Conv2d(hidden, hidden, 3, padding=1)
        self.c3 = nn.Conv2d(hidden, hidden, 3, padding=1)
        self.c4 = nn.Conv2d(hidden, n_out, 1)

    def density(self, tokens: Tensor) -> Tensor:
        """(B, N, D) → 密度の地図 (B, K, g, g)．"""
        b, n, d = tokens.shape
        g = math.isqrt(n)
        if g * g != n:
            raise ValueError(f"パッチトークンの数が平方数でない: {n}")
        x = self.norm(tokens).transpose(1, 2).reshape(b, d, g, g)
        x = F.gelu(self.c1(x))
        x = F.gelu(self.c2(x))
        x = F.gelu(self.c3(x))
        return F.softplus(self.c4(x))

    def forward(self, tokens: Tensor) -> Tensor:
        return self.density(tokens).sum(dim=(2, 3))


@dataclass
class CountSettings:
    lr: float = 1e-3
    weight_decay: float = 0.01
    batch: int = 256
    epochs: int = 30


@dataclass
class CountResult:
    pred: np.ndarray  # テスト用の領域の数の予測 (n, K)
    history: list[dict]
    best_epoch: int
    baseline: np.ndarray  # 学習用の領域の中央値 (K,)


@torch.no_grad()
def init_output_bias(model: CountHead, y_train: Tensor, n_tokens: int) -> None:
    """最後の畳み込みの bias を，最初の予測が学習用の領域の種類ごとの平均になる値にする．

    既定の初期値では最初の予測が n_tokens × softplus(0)（196 トークンで約 136）になり，絶対誤差の損失がこれを一気に下げると
    softplus の手前が大きな負になって勾配が消え，すべての数が 0 の予測に潰れる．
    """
    per_token = y_train.float().mean(0).clamp_min(1e-3) / n_tokens
    model.c4.bias.copy_(torch.log(torch.expm1(per_token)).to(model.c4.bias.device))


@torch.no_grad()
def predict(model: CountHead, x: Tensor, batch: int = 512, device: torch.device | None = None) -> Tensor:
    model.eval()
    dev = device or next(model.parameters()).device
    return torch.cat([model(x[a:a + batch].to(dev).float()).cpu() for a in range(0, len(x), batch)])


def train_count_head(x_train: Tensor, y_train: Tensor, x_val: Tensor, y_val: Tensor, x_test: Tensor, seed: int,
                     settings: CountSettings = CountSettings(), device: str | torch.device = "cpu") -> CountResult:
    """トークンは (領域, N, D)（float16 のままでよい．バッチごとに float32 にする）．数は (領域, K)．"""
    device = torch.device(device)
    torch.manual_seed(seed)
    model = CountHead(x_train.shape[-1], y_train.shape[1]).to(device)
    init_output_bias(model, y_train, x_train.shape[1])
    opt =torch.optim.AdamW(model.parameters(), lr=settings.lr, weight_decay=settings.weight_decay)
    steps_per_epoch = math.ceil(len(x_train) / settings.batch)
    total = steps_per_epoch * settings.epochs
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 0.5 * (1 + math.cos(math.pi * min(s, total) / total)))
    g = torch.Generator().manual_seed(seed)
    yt = y_train.float()
    base = median_baseline(y_train.numpy())
    yv = y_val.numpy()
    best, best_val, best_epoch = None, float("inf"), -1
    history = []
    for epoch in range(settings.epochs):
        model.train()
        perm = torch.randperm(len(x_train), generator=g)
        tot = 0.0
        for a in range(0, len(perm), settings.batch):
            idx = perm[a:a + settings.batch]
            pred = model(x_train[idx].to(device).float())
            loss = F.l1_loss(pred, yt[idx].to(device))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            tot += float(loss.detach()) * len(idx)
        val = normalized_mae(yv, predict(model, x_val).numpy(), base)
        history.append({"epoch": epoch, "train_l1": tot / len(perm), "val_main": val, "lr": opt.param_groups[0]["lr"]})
        if val < best_val:
            best_val, best_epoch = val, epoch
            best = copy.deepcopy(model.state_dict())
    model.load_state_dict(best)
    return CountResult(predict(model, x_test).numpy(), history, best_epoch, base)
