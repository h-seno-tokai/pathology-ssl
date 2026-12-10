import pytest
import torch

from pathssl import amp


def test_cpu_never_uses_amp(monkeypatch):
    for name in ("auto", "bf16", "fp16", "fp32"):
        monkeypatch.setenv(amp.ENV, name)
        assert amp.amp_dtype("cpu") == torch.float32
        with amp.autocast(torch.device("cpu")):
            y = torch.ones(2, 2) @ torch.ones(2, 2)
        assert y.dtype == torch.float32


def test_bad_name(monkeypatch):
    monkeypatch.setenv(amp.ENV, "half")
    with pytest.raises(ValueError):
        amp.amp_dtype("cpu")


def test_check_finite_only_in_fp16(monkeypatch):
    x = torch.tensor([1.0, float("inf")])
    monkeypatch.setenv(amp.ENV, "fp16")
    amp.check_finite(x, "x")  # CPU では自動混合精度を使わないので確かめない


@pytest.mark.gpu
def test_cuda_choice(monkeypatch):
    dev = torch.device("cuda")
    monkeypatch.delenv(amp.ENV, raising=False)
    want = torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16
    assert amp.amp_dtype(dev) == want
    for name, dt in (("bf16", torch.bfloat16), ("fp16", torch.float16), ("fp32", torch.float32)):
        monkeypatch.setenv(amp.ENV, name)
        assert amp.amp_dtype(dev) == dt
        x = torch.ones(4, 4, device=dev)
        with amp.autocast(dev):
            y = x @ x
        assert y.dtype == dt
    monkeypatch.setenv(amp.ENV, "fp16")
    with pytest.raises(FloatingPointError):
        amp.check_finite(torch.tensor([float("nan")], device=dev), "x")
    monkeypatch.setenv(amp.ENV, "bf16")
    amp.check_finite(torch.tensor([float("nan")], device=dev), "x")  # bfloat16 では確かめない（今までの挙動のまま）
