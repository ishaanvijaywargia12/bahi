import random

import pytest

from bahi import gstin


def test_known_example_checksum():
    # Widely published GSTIN format example
    assert gstin.checksum_char("27AAPFU0939F1Z") == "V"
    assert gstin.is_valid("27AAPFU0939F1ZV")


@pytest.mark.parametrize("bad,reason", [
    ("27AAPFU0939F1ZW", "checksum"), ("27AAPFU0939F1Z", "length"), ("99AAPFU0939F1ZV", "state"),
    ("27AAPF10939F1ZV", "pattern"), (None, "missing"),
])
def test_invalid(bad, reason):
    assert not gstin.is_valid(bad)
    assert reason in gstin.explain(bad)


def test_random_gstins_are_valid_and_in_state():
    rng = random.Random(0)
    for code in gstin.STATES:
        g = gstin.random_gstin(rng, code)
        assert gstin.is_valid(g) and g.startswith(code)


def test_single_char_typo_is_caught():
    g = gstin.random_gstin(random.Random(1), "29")
    for i in range(2, 14):
        alt = "1" if g[i] != "1" else "2"
        if g[i].isalpha():
            alt = "B" if g[i] != "B" else "C"
        bad = g[:i] + alt + g[i + 1:]
        assert not gstin.is_valid(bad), bad
