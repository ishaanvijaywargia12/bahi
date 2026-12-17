import json
import random
import re
from dataclasses import dataclass
from datetime import date

import pytest
from PIL import Image

from bahi import checks, gstin
from bahi.review import (GSTIN_PATTERN, fields_to_reask, reask_prompt, reask_schema, review, top_level)
from bahi.synth.content import make_invoice

TODAY = date(2026, 12, 6)
IMG = Image.new("RGB", (64, 64))


@dataclass
class FakeEx:
    text: str


def good_invoice(seed=1) -> dict:
    inv = make_invoice(random.Random(seed)).gt
    assert not checks.failures(inv, TODAY)
    return inv


def fake_model(answer: dict | str, calls: list):
    def extract(image, prompt, schema):
        calls.append((prompt, schema))
        return FakeEx(answer if isinstance(answer, str) else json.dumps(answer))
    return extract


def corrupt_gstin(g: str) -> str:
    """Swap one letter for a different letter so the checksum fails."""
    c = "A" if g[2] != "A" else "B"
    bad = g[:2] + c + g[3:]
    assert not gstin.is_valid(bad)
    return bad


def test_top_level_paths():
    assert top_level("items[3].rate") == "items" and top_level("cgst") == "cgst" and top_level("items") == "items"


def test_clean_invoice_is_not_reasked_or_flagged():
    calls = []
    r = review(IMG, good_invoice(), fake_model({}, calls), today=TODAY)
    assert calls == [] and r.flags == {} and r.reasked == []


def test_reask_fixes_gstin_and_clears_flag():
    inv = good_invoice()
    bad = dict(inv, seller_gstin=corrupt_gstin(inv["seller_gstin"]))
    calls = []
    r = review(IMG, bad, fake_model({"seller_gstin": inv["seller_gstin"]}, calls), today=TODAY)
    assert len(calls) == 1  # exactly one re-ask
    prompt, schema = calls[0]
    assert r.reasked == ["seller_gstin"] and schema["required"] == ["seller_gstin"]
    assert "checksum" in prompt.lower() or "check character" in prompt.lower()
    assert r.accepted and r.pred["seller_gstin"] == inv["seller_gstin"] and r.flags == {}


def test_unhelpful_reask_keeps_first_answer_and_flags_field():
    inv = good_invoice()
    bad = dict(inv, seller_gstin=corrupt_gstin(inv["seller_gstin"]))
    r = review(IMG, bad, fake_model({"seller_gstin": bad["seller_gstin"]}, []), today=TODAY)
    assert not r.accepted and r.pred == bad and "seller_gstin" in r.flags
    assert r.flags["seller_gstin"][0].startswith("Seller GSTIN")


def test_reask_cannot_change_fields_it_was_not_asked_about():
    inv = good_invoice()
    bad = dict(inv, seller_gstin=corrupt_gstin(inv["seller_gstin"]))
    sneaky = {"seller_gstin": inv["seller_gstin"], "grand_total": 1.0, "seller_name": "Someone Else"}
    r = review(IMG, bad, fake_model(sneaky, []), today=TODAY)
    assert r.pred["grand_total"] == inv["grand_total"] and r.pred["seller_name"] == inv["seller_name"]


def test_reask_that_makes_things_worse_is_rejected():
    inv = good_invoice()
    bad = dict(inv, grand_total=inv["grand_total"] + 50)
    worse = {k: 0 for k in fields_to_reask(checks.failures(bad, TODAY))}  # zeroes break more checks
    r = review(IMG, bad, fake_model(worse, []), today=TODAY)
    assert not r.accepted and r.pred == bad and "grand_total" in r.flags


def test_garbage_reask_answer_is_handled():
    inv = good_invoice()
    bad = dict(inv, seller_gstin=corrupt_gstin(inv["seller_gstin"]))
    r = review(IMG, bad, fake_model("sorry, I cannot", []), today=TODAY)
    assert r.pred == bad and "seller_gstin" in r.flags


def test_unparseable_first_answer_flags_whole_invoice_without_reask():
    calls = []
    r = review(IMG, None, fake_model({}, calls), today=TODAY)
    assert calls == [] and r.pred is None and "*" in r.flags


def test_item_failure_reasks_whole_item_list():
    inv = good_invoice()
    items = [dict(it) for it in inv["items"]]
    items[0]["rate"] = items[0]["rate"] * 10
    bad = dict(inv, items=items)
    keys = fields_to_reask(checks.failures(bad, TODAY))
    assert "items" in keys
    assert reask_schema(keys)["properties"]["items"]["type"] == "array"


def test_mask_hides_only_the_reasked_values():
    inv = good_invoice()
    bad = dict(inv, seller_gstin=corrupt_gstin(inv["seller_gstin"]))
    failed = checks.failures(bad, TODAY)
    shown = reask_prompt(bad, failed, ["seller_gstin"])
    masked = reask_prompt(bad, failed, ["seller_gstin"], mask=True)
    assert bad["seller_gstin"] in shown.split("These checks failed")[0]
    assert '"seller_gstin":"?"' in masked and bad["seller_name"] in masked


@pytest.mark.parametrize("seed", range(50))
def test_gstin_schema_pattern_accepts_every_valid_gstin(seed):
    rng = random.Random(seed)
    g = gstin.random_gstin(rng, rng.choice(sorted(gstin.STATES)))
    assert re.fullmatch(GSTIN_PATTERN.strip("^$"), g)


def test_gstin_schema_pattern_rejects_letter_digit_swaps():
    g = gstin.random_gstin(random.Random(0), "27")
    assert not re.fullmatch(GSTIN_PATTERN.strip("^$"), g[:2] + "0" + g[3:])   # digit in a letter position
    assert not re.fullmatch(GSTIN_PATTERN.strip("^$"), g[:7] + "O" + g[8:])   # letter in a digit position
    assert not re.fullmatch(GSTIN_PATTERN.strip("^$"), g[:13] + "2" + g[14:])  # Z -> 2


def test_mask_works_for_item_lists():
    inv = good_invoice()
    items = [dict(it) for it in inv["items"]]
    items[0]["rate"] = items[0]["rate"] * 10
    bad = dict(inv, items=items)
    failed = checks.failures(bad, TODAY)
    assert '"items":"?"' in reask_prompt(bad, failed, fields_to_reask(failed), mask=True)


def test_reasked_place_of_supply_stays_flagged_even_when_checks_pass():
    inv = good_invoice(4)  # an inter-state (IGST) invoice
    seller = inv["seller_gstin"][:2]
    assert inv["igst"] > 0
    bad = dict(inv, place_of_supply=seller)  # same as seller state but IGST charged -> regime check fails
    other = next(c for c in sorted(gstin.STATES) if c not in (seller, inv["place_of_supply"]))
    r = review(IMG, bad, fake_model({"place_of_supply": other, "cgst": inv["cgst"], "sgst": inv["sgst"],
                                     "igst": inv["igst"]}, []), today=TODAY)
    assert r.accepted and not checks.failures(r.pred, TODAY)  # passes every check...
    assert "place_of_supply" in r.flags                        # ...but is still shown to the user


def test_reask_cannot_drop_a_buyer_gstin_to_pass_the_checks():
    inv = next(i for i in (good_invoice(s) for s in range(50)) if i["buyer_gstin"])
    bad = dict(inv, buyer_gstin=corrupt_gstin(inv["buyer_gstin"]))
    r = review(IMG, bad, fake_model({"buyer_gstin": None}, []), today=TODAY)
    assert r.pred["buyer_gstin"] == bad["buyer_gstin"] and "buyer_gstin" in r.flags
