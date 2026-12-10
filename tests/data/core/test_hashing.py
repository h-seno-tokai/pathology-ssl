from pathssl.data.core.hashing import sha256_hex, sha256_int


def test_sha256_helpers_are_stable():
    assert sha256_hex("salt", "id") == sha256_hex("salt|id", sep="|")
    assert sha256_hex("a", "b") != sha256_hex("b", "a")
    assert sha256_int("x") == int(sha256_hex("x"), 16)
