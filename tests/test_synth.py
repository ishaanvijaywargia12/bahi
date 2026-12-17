import json
import random
from datetime import date
from pathlib import Path

import pytest

from bahi import checks
from bahi.schema import ITEM_FIELDS, HEADER_FIELDS, TOTAL_FIELDS, extract_json, to_target
from bahi.synth.build import make_sample
from bahi.synth.content import amount_in_words, inr, make_invoice
from bahi.synth.render import SYS, TEMPLATES

FAR_FUTURE = date(2100, 1, 1)
needs_mac_fonts = pytest.mark.skipif(not Path(SYS).exists(), reason="draws invoices with macOS fonts")


@pytest.mark.parametrize("seed", range(300))
def test_ground_truth_passes_every_gst_check(seed):
    inv = make_invoice(random.Random(seed)).gt
    fails = checks.failures(inv, today=FAR_FUTURE)
    assert not fails, [f.message for f in fails]


def test_intra_vs_inter_state_taxes():
    rng = random.Random(7)
    seen = set()
    for _ in range(200):
        c = make_invoice(rng)
        gt = c.gt
        intra = gt["seller_gstin"][:2] == gt["place_of_supply"]
        assert intra != c.extra["inter_state"]
        if intra:
            assert gt["igst"] == 0 and gt["cgst"] == gt["sgst"]
        else:
            assert gt["cgst"] == gt["sgst"] == 0
        seen.add(intra)
        if gt["buyer_gstin"] is None:
            assert c.extra["b2c"]
    assert seen == {True, False}


def test_target_round_trips_through_json_extraction():
    gt = make_invoice(random.Random(3)).gt
    s = to_target(gt)
    assert extract_json("Sure! ```json\n" + s + "\n```") == json.loads(s)
    assert list(json.loads(s)) == HEADER_FIELDS + ["items"] + TOTAL_FIELDS
    assert all(list(it) == ITEM_FIELDS for it in json.loads(s)["items"])


@needs_mac_fonts
def test_generation_is_deterministic():
    a = make_sample(42, "test")
    b = make_sample(42, "test")
    assert a[1] == b[1] and a[2] == b[2] and a[0].tobytes() == b[0].tobytes()


@needs_mac_fonts
@pytest.mark.parametrize("template", TEMPLATES)
def test_every_template_renders(template):
    img, target, t, mode = make_sample(5, "x", template=template)
    assert t == template and max(img.size) <= 1600 and min(img.size) > 300
    assert target["items"]


@needs_mac_fonts
def test_unseen_template_only_in_test_unseen():
    from bahi.synth.render import UNSEEN_TEMPLATE
    for i in range(60):
        assert make_sample(i, "train")[2] != UNSEEN_TEMPLATE
        assert make_sample(30_000_000 + i, "test_unseen")[2] == UNSEEN_TEMPLATE


def test_indian_formatting():
    assert inr(1234567.5) == "12,34,567.50"
    assert inr(999) == "999.00"
    assert amount_in_words(177730.82) == "Rupees One Lakh Seventy Seven Thousand Seven Hundred Thirty and Eighty Two Paise Only"
    assert amount_in_words(10_000_000) == "Rupees One Crore Only"
