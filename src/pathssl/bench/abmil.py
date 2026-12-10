"""症例の多クラス分類のヘッド（ABMIL．Ilse ら 2018）と学習．

- 構成: 線形の射影（D → 128），gated attention（128 → 128 の tanh の枝と sigmoid の枝の積を 128 → 1 で 1 つの値にする），
  タイルの softmax による重み付きの和，分類器（128 → 128 → 64 → C，ReLU）．dropout はなし．重みの初期値は PyTorch の既定．
- 学習: 交差エントロピー，AdamW（学習率 1e-3，weight decay 0.01），学習率は一定，バッチ 32 症例（学習用の症例はエポックごとに
  並べ替え，最後の半端なバッチも使う），最大 100 エポック．各エポックの終わりに検証用の症例の交差エントロピーの平均を計算し，
  それまでの最小値より小さければ重みを保存する．20 エポック続けて更新されなければ止め，保存した重みでテスト用の症例を予測する．
"""

from __future__ import annotations

import copy
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn


class ABMIL(nn.Module):
    def __init__(self, in_dim: int, n_classes: int, hidden: int = 128):
        super().__init__()
        self.proj = nn.Linear(in_dim, hidden)
        self.att_tanh = nn.Linear(hidden, hidden)
        self.att_sigm = nn.Linear(hidden, hidden)
        self.att_out = nn.Linear(hidden, 1)
        self.classifier = nn.Sequential(nn.Linear(hidden, 128), nn.ReLU(), nn.Linear(128, 64), nn.ReLU(),
                                        nn.Linear(64, n_classes))

    def forward(self, x: Tensor) -> tuple[Tensor, Tensor]:
        """x: (B, N, D) → (ロジット (B, C)，注意の重み (B, N))．"""
        h = self.proj(x)
        a = self.att_out(torch.tanh(self.att_tanh(h)) * torch.sigmoid(self.att_sigm(h))).squeeze(-1)
        w = a.softmax(-1)
        z = (w.unsqueeze(-1) * h).sum(1)
        return self.classifier(z), w


@dataclass
class AbmilSettings:
    lr: float = 1e-3
    weight_decay: float = 0.01
    batch: int = 32
    max_epochs: int = 100
    patience: int = 20


@dataclass
class AbmilResult:
    probs: np.ndarray  # テスト用の症例の確率 (n, C)
    attention: np.ndarray  # (n, N)
    history: list[dict]
    best_epoch: int


@torch.no_grad()
def _predict(model: ABMIL, x: Tensor, batch: int = 256) -> tuple[Tensor, Tensor]:
    model.eval()
    logits, att = [], []
    for a in range(0, len(x), batch):
        lo, w = model(x[a:a + batch])
        logits.append(lo)
        att.append(w)
    return torch.cat(logits), torch.cat(att)


def train_abmil(x_train: Tensor, y_train: Tensor, x_val: Tensor, y_val: Tensor, x_test: Tensor, n_classes: int,
                seed: int, settings: AbmilSettings = AbmilSettings(), device: str | torch.device = "cpu") -> AbmilResult:
    """特徴は (症例, タイル, D)．float16 で保存したものは float32 にして使う．"""
    device = torch.device(device)
    torch.manual_seed(seed)
    model = ABMIL(x_train.shape[-1], n_classes).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=settings.lr, weight_decay=settings.weight_decay)
    g = torch.Generator().manual_seed(seed)
    xt, yt = x_train.float().to(device), y_train.long().to(device)
    xv, yv = x_val.float().to(device), y_val.long().to(device)
    best, best_loss, best_epoch, since = None, float("inf"), -1, 0
    history = []
    for epoch in range(settings.max_epochs):
        model.train()
        perm = torch.randperm(len(xt), generator=g).to(device)
        tot, n = 0.0, 0
        for a in range(0, len(perm), settings.batch):
            idx = perm[a:a + settings.batch]
            logits, _ = model(xt[idx])
            loss = F.cross_entropy(logits, yt[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            tot += float(loss.detach()) * len(idx)
            n += len(idx)
        lv, _ = _predict(model, xv)
        val_loss = float(F.cross_entropy(lv, yv))
        val_acc = float((lv.argmax(1) == yv).float().mean())
        history.append({"epoch": epoch, "train_loss": tot / max(n, 1), "val_loss": val_loss, "val_acc": val_acc})
        if val_loss < best_loss:
            best_loss, best_epoch, since = val_loss, epoch, 0
            best = copy.deepcopy(model.state_dict())
        else:
            since += 1
            if since >= settings.patience:
                break
    model.load_state_dict(best)
    lo, att = _predict(model, x_test.float().to(device))
    return AbmilResult(lo.softmax(-1).cpu().numpy(), att.cpu().numpy(), history, best_epoch)
