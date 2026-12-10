"""勾配の蓄積（optim.accum_steps）の試験（GPU が要る）．

同じ 8 枚を，1 回の forward で処理したときと，4 枚ずつ 2 回に分けて蓄積したときで，optimizer に渡る勾配が一致するかを見る．
バッチの統計を使う項（CLS の予測の分散と共分散，MoE の補助の損失）は回ごとに計算するので，比べるときは係数を 0 にする．
切り出しの乱数は回ごとに変わるので，入力の画像を作る関数は乱数を使わないものに差し替える．
"""
from __future__ import annotations

from pathlib import Path

import pytest
import torch

from tests.support.trainers import load_cfg, make_trainer, patch_jepa, synthetic

pytestmark = pytest.mark.gpu

REPO = Path(__file__).resolve().parents[2]


def _fixed_view(img, spec, g, color=True):
    x = img[:, :, 84:308, 84:308].float().div(255.0).sub(0.5)
    return x, x


def _trainer(tmp_path: Path, preset: str, accum: int, extra: list[str] = ()):
    cfg = load_cfg("ij-d12.yaml", overrides=[
        f"model.preset={preset}", "optim.batch_size=8", f"optim.accum_steps={accum}", "optim.compile=false",
        "optim.clip_grad=1.0e9", "reg.vicreg.var_weight=0.0", "reg.vicreg.cov_weight=0.0", "ssl.moe_aux_weight=0.0", *extra])
    dev = torch.device("cuda", 0)
    return make_trainer(cfg, tmp_path, dev)


def _batch(tr, n: int):
    return synthetic(tr, n, 0)


def _split(batch: dict, parts: int) -> list[dict]:
    out = []
    for i in range(parts):
        d = {}
        for k, v in batch.items():
            if isinstance(v, torch.Tensor) and v.ndim and v.shape[0] == batch["img"].shape[0]:
                d[k] = v.chunk(parts)[i]
            else:
                d[k] = v
        out.append(d)
    return out


def _grads_after_step(tr, batches) -> dict[str, torch.Tensor]:
    got = {}

    def capture():
        for name, p in tr.student.named_parameters():
            if p.grad is not None:
                got[name] = p.grad.detach().float().clone()

    tr.opt.step = capture
    tr.train_step(batches)
    return got


@pytest.mark.parametrize("preset", ["D12", "M12"])
def test_accumulated_gradient_matches_full_batch(monkeypatch, tmp_path, preset):
    patch_jepa(monkeypatch, "single_view", _fixed_view)
    a, b = _trainer(tmp_path, preset, 1), _trainer(tmp_path, preset, 2)
    for (na, pa), (nb, pb) in zip(a.student.named_parameters(), b.student.named_parameters()):
        assert na == nb and torch.equal(pa, pb)  # 同じ種で同じ初期値
    full = _batch(a, 8)
    ga = _grads_after_step(a, [full])
    gb = _grads_after_step(b, _split(full, 2))
    assert ga.keys() == gb.keys() and len(ga) > 0
    va = torch.cat([v.flatten() for v in ga.values()])
    vb = torch.cat([gb[k].flatten() for k in ga])
    cos = torch.nn.functional.cosine_similarity(va, vb, dim=0)
    ratio = vb.norm() / va.norm()
    assert cos > 0.999, cos
    assert abs(ratio - 1) < 0.01, ratio  # 回数で割り忘れると 2 になる


def test_accum_updates_once_and_counts_all_micro_batches(monkeypatch, tmp_path):
    """更新のステップは 1 つだけ進み，EMA は 1 回，MoE の負荷はすべての回の振り分けを数える．"""
    patch_jepa(monkeypatch, "single_view", _fixed_view)
    tr = _trainer(tmp_path, "M12", 4)
    full = _batch(tr, 8)
    import pathssl.methods.regularizers.moe_aux as MA

    orig = MA.update_moe_bias

    def spy(seen: list):
        def f(student_layers, teacher_layers):
            seen.append([sum(int(r.counts.sum()) for r in (m.records or []) if r.grad) for m in student_layers])
            orig(student_layers, teacher_layers)
        return f

    seen, seen_one = [], []
    monkeypatch.setattr(MA, "update_moe_bias", spy(seen))
    t0 = [p.detach().clone() for p in tr.t_params]
    tr.train_step(_split(full, 4))
    assert tr.step == 1
    mom = tr.sched.at(0)["ema"]
    s1 = tr.s_params
    for before, after, s in zip(t0, tr.t_params, s1):
        torch.testing.assert_close(after, before * mom + s.detach() * (1 - mom), rtol=1e-5, atol=1e-6)
    one = _trainer(tmp_path, "M12", 1)
    monkeypatch.setattr(MA, "update_moe_bias", spy(seen_one))
    one.train_step([full])
    assert seen == seen_one  # 2 枚ずつ 4 回でも，8 枚を 1 回でも，数えるトークンの合計は同じ


def test_wrong_number_of_batches_and_divisibility(tmp_path):
    with pytest.raises(ValueError):
        _trainer(tmp_path, "D12", 3)  # 8 は 3 で割り切れない
    tr = _trainer(tmp_path, "D12", 2)
    with pytest.raises(ValueError):
        tr.train_step([_batch(tr, 4)])


def test_resume_with_different_accum_is_rejected(tmp_path):
    tr = _trainer(tmp_path, "D12", 2)
    d = {"config": {"optim": {"accum_steps": 1}}}
    with pytest.raises(ValueError):
        tr._check_accum(d)
    tr._check_accum({"config": {"optim": {"accum_steps": 2}}})


def test_dino_trainer_rejects_accum(tmp_path):
    from tests.support.trainers import build_trainer

    cfg = load_cfg("d12.yaml",
                            overrides=["optim.batch_size=8", "optim.accum_steps=2", "optim.compile=false"])
    with pytest.raises(ValueError, match="勾配の蓄積"):
        build_trainer(cfg, tmp_path, torch.device("cuda", 0))
