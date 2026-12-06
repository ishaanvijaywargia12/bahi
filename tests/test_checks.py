import copy
import random
from datetime import date

from bahi import checks
from bahi.synth.content import make_invoice

TODAY = date(2026, 12, 5)


def _inv(inter: bool):
    rng = random.Random(11)
    while True:
        c = make_invoice(rng)
        if c.extra["inter_state"] == inter and not c.extra["b2c"]:
            return c.gt


def names(inv):
    return {f.name for f in checks.failures(inv, today=TODAY)}


def test_clean_invoice_passes():
    assert names(_inv(False)) == set() and names(_inv(True)) == set()


def test_bad_gstin_flagged():
    inv = _inv(False)
    g = inv["seller_gstin"]
    inv["seller_gstin"] = g[:-1] + ("A" if g[-1] != "A" else "B")
    assert "seller_gstin" in names(inv)


def test_item_math_and_sum():
    inv = _inv(False)
    inv["items"][0]["taxable_value"] += 100
    n = names(inv)
    assert "item_0_math" in n and "items_sum" in n


def test_wrong_regime_intra_with_igst():
    inv = _inv(False)
    inv["igst"], inv["cgst"], inv["sgst"] = inv["cgst"] * 2, 0, 0
    assert "tax_regime" in names(inv)


def test_wrong_regime_inter_with_cgst():
    inv = _inv(True)
    inv["cgst"] = inv["sgst"] = inv["igst"] / 2
    inv["igst"] = 0
    assert "tax_regime" in names(inv)


def test_total_mismatch():
    inv = _inv(True)
    inv["grand_total"] += 10
    assert "grand_total" in names(inv)


def test_dates():
    inv = _inv(True)
    for bad in ["2016-05-01", "2030-01-01", "31/02/2024", None]:
        inv["invoice_date"] = bad
        assert "invoice_date" in names(inv), bad
    inv["invoice_date"] = "15/08/2023"  # other formats are normalised, not rejected
    assert "invoice_date" not in names(inv)


def test_b2c_without_buyer_gstin_is_fine():
    inv = _inv(False)
    inv["buyer_gstin"] = None
    assert not names(inv)


def test_checks_do_not_mutate():
    inv = _inv(True)
    before = copy.deepcopy(inv)
    inv["grand_total"] = "abc"
    checks.run_all(inv, today=TODAY)
    before["grand_total"] = "abc"
    assert inv == before


def test_seller_and_buyer_gstin_must_differ():
    import random as _r
    from bahi.synth.content import make_invoice
    inv = next(c.gt for c in (make_invoice(_r.Random(i)) for i in range(50)) if c.gt["buyer_gstin"])
    assert not checks.failures(inv, date(2026, 12, 6))
    same = dict(inv, seller_gstin=inv["buyer_gstin"])
    assert "gstins_distinct" in [c.name for c in checks.failures(same, date(2026, 12, 6))]
