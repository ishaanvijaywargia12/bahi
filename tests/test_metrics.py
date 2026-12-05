import copy
import random

from bahi.metrics import Scorer, align_items, field_equal
from bahi.synth.content import make_invoice


def test_perfect_prediction():
    gt = make_invoice(random.Random(2)).gt
    s = Scorer()
    assert s.add(copy.deepcopy(gt), gt)["whole_correct"]
    summ = s.summary()
    assert summ["whole_invoice_accuracy"] == 1.0 and summ["items"]["f1"] == 1.0


def test_normalisation():
    assert field_equal("invoice_date", "05/03/2024", "2024-03-05")
    assert field_equal("place_of_supply", "Karnataka (29)", "29")
    assert field_equal("seller_gstin", "29abcde1234f1z5", "29ABCDE1234F1Z5")
    assert field_equal("grand_total", "1,23,456.00", 123456.0)
    assert field_equal("igst", None, 0.0)
    assert not field_equal("grand_total", 100.0, 101.0)


def test_item_order_does_not_matter_and_missing_item_counts():
    gt = make_invoice(random.Random(9)).gt
    while len(gt["items"]) < 3:
        gt = make_invoice(random.Random(len(gt["items"]) + 100)).gt
    pred = copy.deepcopy(gt)
    pred["items"] = list(reversed(pred["items"]))[:-1]
    s = Scorer()
    detail = s.add(pred, gt)
    assert not detail["whole_correct"] and detail["wrong_fields"] == ["items"]
    it = s.summary()["items"]
    assert it["precision"] == 1.0 and it["recall"] < 1.0
    assert len(align_items(pred["items"], gt["items"])) == len(gt["items"])


def test_parse_failure_counts_as_wrong():
    gt = make_invoice(random.Random(4)).gt
    s = Scorer()
    s.add(None, gt)
    summ = s.summary()
    assert summ["json_parse_failure_rate"] == 1.0 and summ["whole_invoice_accuracy"] == 0.0
    assert summ["fields"]["seller_gstin"]["recall"] == 0.0


def test_item_numbers_compare_numerically():
    # regression: item fields were scored as strings, so 18 != 18.0
    gt = make_invoice(random.Random(5)).gt
    pred = copy.deepcopy(gt)
    for it in pred["items"]:
        it["gst_rate"] = int(it["gst_rate"])
        it["qty"] = str(it["qty"])
        it["rate"] = f"{it['rate']:,.2f}"
    s = Scorer()
    assert s.add(pred, gt)["whole_correct"]
    assert s.summary()["fields"]["item.gst_rate"]["exact_match"] == 1.0
