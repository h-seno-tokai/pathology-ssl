import ctypes

from pathssl.data.core.memory import release_memory


class _Libc:
    def __init__(self):
        self.calls = []

    def malloc_trim(self, pad):
        self.calls.append(pad)


def test_release_memory_asks_glibc_to_trim_the_heap(monkeypatch):
    libc = _Libc()
    monkeypatch.setattr(ctypes, "CDLL", lambda name: libc)
    assert release_memory() is None
    assert libc.calls == [0]


def test_release_memory_does_nothing_where_libc_cannot_be_loaded(monkeypatch):
    def cdll(name):
        raise OSError(f"{name}: cannot open shared object file")

    monkeypatch.setattr(ctypes, "CDLL", cdll)
    assert release_memory() is None


def test_release_memory_does_nothing_where_libc_has_no_malloc_trim(monkeypatch):
    monkeypatch.setattr(ctypes, "CDLL", lambda name: object())
    assert release_memory() is None


def test_release_memory_runs_against_the_real_libc():
    assert release_memory() is None
