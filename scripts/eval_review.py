"""Score the check → re-ask → flag pipeline on top of a model's cached first answers.

    python scripts/evaluate.py --name gguf-Q8_0 --gguf models/gguf/bahi-lora-r16-Q8_0.gguf --split val --n 100
    python scripts/eval_review.py --name gguf-Q8_0 --gguf models/gguf/bahi-lora-r16-Q8_0.gguf --split val --n 100 --variant show

First answers come from runs/eval/<name>/<split>/predictions.jsonl (greedy decoding, so re-running them would give the
same text). Only invoices that fail a check are sent to the model again. Writes runs/review/<name>-<variant>/<split>/.

Besides accuracy, this measures what matters for trust:
- silent errors: invoices that are wrong but carry no flag (the user would accept them unchecked);
- false alarms: invoices that are right but flagged (the user is asked to check for nothing);
- field-level flag recall: share of wrong fields that are flagged.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from PIL import Image  # noqa: E402

from bahi.metrics import Scorer  # noqa: E402
from bahi.review import review, to_dict, top_level  # noqa: E402

TODAY = date(2026, 12, 6)  # fixed so results don't drift; synthetic dates run to 2026-11-29


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--gguf", required=True)
    ap.add_argument("--mmproj", default="models/gguf/mmproj-bahi-F16.gguf")
    ap.add_argument("--split", default="test")
    ap.add_argument("--data", default="data/synth")
    ap.add_argument("--n", type=int, default=0)
    ap.add_argument("--variant", choices=["show", "mask"], default="show")
    ap.add_argument("--today", default=TODAY.isoformat(), help="date for the 'not in the future' check")
    a = ap.parse_args()

    rows = sorted((json.loads(l) for l in open(Path(a.data) / a.split / "labels.jsonl")), key=lambda r: r["id"])
    rows = rows[: a.n] if a.n else rows
    if not rows:
        raise SystemExit(f"No labelled invoices in {Path(a.data) / a.split}/labels.jsonl")
    today = date.fromisoformat(a.today)
    first = {p["id"]: p for p in map(json.loads, open(Path("runs/eval") / a.name / a.split / "predictions.jsonl"))}
    missing = [r["id"] for r in rows if r["id"] not in first]
    assert not missing, f"{len(missing)} first answers missing: run scripts/evaluate.py first"

    out_dir = Path("runs/review") / f"{a.name}-{a.variant}" / a.split
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_path = out_dir / "reviewed.jsonl"
    done = {d["id"]: d for d in map(json.loads, open(cache_path))} if cache_path.exists() else {}

    from bahi.gguf_runtime import LlamaServer

    todo = [r for r in rows if r["id"] not in done]
    if todo:
        with LlamaServer(a.gguf, a.mmproj) as srv, cache_path.open("a") as f:
            ex = lambda im, pr, sc: srv.extract(im, prompt=pr, json_schema=sc)  # noqa: E731
            for k, r in enumerate(todo, 1):
                img = Image.open(Path(a.data) / a.split / r["image"])
                d = {"id": r["id"], **to_dict(review(img, first[r["id"]]["pred"], ex, today=today, mask=a.variant == "mask"))}
                f.write(json.dumps(d, ensure_ascii=False) + "\n")
                f.flush()
                done[r["id"]] = d
                if d["reasked"]:
                    print(f"[{k}/{len(todo)}] {r['id']} reasked {d['reasked']} accepted={d['accepted']} "
                          f"{d['n_fail_first']}->{d['n_fail_final']}", flush=True)

    s_first, s_final = Scorer(), Scorer()
    n = len(rows)
    reasked = accepted = flagged = silent = false_alarm = 0
    wrong_fields = flagged_wrong = flagged_fields = flagged_fields_wrong = 0
    fixed = broken = 0
    examples = []
    for r in rows:
        d, t = done[r["id"]], r["target"]
        ign = r.get("ignore", ())
        a_first = s_first.add(first[r["id"]]["pred"], t, ign)
        a_final = s_final.add(d["pred"], t, ign)
        reasked += bool(d["reasked"])
        accepted += d["accepted"]
        fixed += (not a_first["whole_correct"]) and a_final["whole_correct"]
        broken += a_first["whole_correct"] and not a_final["whole_correct"]
        flag_keys = {top_level(f) for f in d["flags"]}
        wrong = set(a_final["wrong_fields"]) if d["pred"] is not None else {"*"}
        is_flagged = bool(d["flags"])
        flagged += is_flagged
        silent += (not a_final["whole_correct"]) and not is_flagged
        false_alarm += a_final["whole_correct"] and is_flagged
        wrong_fields += len(wrong)
        flagged_wrong += len(wrong & flag_keys) if "*" not in flag_keys else len(wrong)
        flagged_fields += len(flag_keys)
        flagged_fields_wrong += len(flag_keys & wrong)
        if d["reasked"] and len(examples) < 20:
            examples.append({"id": r["id"], "reasked": d["reasked"], "accepted": d["accepted"],
                             "first": {k: (d["first_pred"] or {}).get(k) for k in d["reasked"] if k != "items"},
                             "final": {k: (d["pred"] or {}).get(k) for k in d["reasked"] if k != "items"},
                             "true": {k: t[k] for k in d["reasked"] if k != "items"}, "flags": d["flags"]})
    sf, sl = s_first.summary(), s_final.summary()
    reask_secs = [d["seconds_reask"] for d in done.values() if d["reasked"]]
    res = {
        "name": a.name, "variant": a.variant, "split": a.split, "n": n,
        "whole_invoice_accuracy_first": sf["whole_invoice_accuracy"],
        "whole_invoice_accuracy_final": sl["whole_invoice_accuracy"],
        "invoices_fixed_by_reask": fixed, "invoices_broken_by_reask": broken,
        "reask_rate": reasked / n, "reask_accepted_rate": accepted / n,
        "flagged_rate": flagged / n,
        "silent_error_rate": silent / n,  # wrong and not flagged
        "false_alarm_rate": false_alarm / n,  # right but flagged
        "accuracy_of_unflagged": sum(1 for r in rows if not done[r["id"]]["flags"]
                                     and Scorer().add(done[r["id"]]["pred"], r["target"], r.get("ignore", ()))["whole_correct"])
                                 / max(1, n - flagged),
        "wrong_fields_flagged_recall": flagged_wrong / max(1, wrong_fields),
        "flagged_fields_precision": flagged_fields_wrong / max(1, flagged_fields),
        "reask_seconds_mean": statistics.mean(reask_secs) if reask_secs else 0.0,
        "added_seconds_per_invoice": sum(reask_secs) / n,
    }
    (out_dir / "metrics.json").write_text(json.dumps(res, indent=1))
    (out_dir / "examples.json").write_text(json.dumps(examples, indent=1, ensure_ascii=False))
    for k, v in res.items():
        print(f"{k:32s} {v:.3f}" if isinstance(v, float) else f"{k:32s} {v}")


if __name__ == "__main__":
    main()
