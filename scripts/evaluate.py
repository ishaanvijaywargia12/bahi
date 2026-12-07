"""Run a model over a split and score it.

    python scripts/evaluate.py --name base --split test --n 100
    python scripts/evaluate.py --name lora --adapter runs/lora/best --split test
    python scripts/evaluate.py --name q4 --gguf models/gguf/bahi-lora-r16-Q4_K_M.gguf --split test   # llama.cpp

Writes runs/eval/<name>/<split>/predictions.jsonl (resumable: finished ids are skipped)
and metrics.json (field metrics + latency + GST-check pass rate + failure examples).
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from PIL import Image  # noqa: E402

from bahi import checks  # noqa: E402
from bahi.metrics import Scorer  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--data", default="data/synth")
    ap.add_argument("--n", type=int, default=0, help="first N examples (0 = all)")
    ap.add_argument("--model", default=None)
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--max-pixels", type=int, default=None)
    ap.add_argument("--gguf", default=None, help="GGUF language model: run through llama.cpp instead of PyTorch")
    ap.add_argument("--mmproj", default="models/gguf/mmproj-bahi-F16.gguf")
    a = ap.parse_args()

    from bahi import model as M

    max_pixels = a.max_pixels or M.DEFAULT_MAX_PIXELS
    rows = [json.loads(l) for l in (Path(a.data) / a.split / "labels.jsonl").read_text().splitlines() if l.strip()]
    rows.sort(key=lambda r: r["id"])
    if not rows:
        raise SystemExit(f"No labelled invoices in {Path(a.data) / a.split}/labels.jsonl")
    if a.n:
        rows = rows[: a.n]
    out_dir = Path("runs/eval") / a.name / a.split
    out_dir.mkdir(parents=True, exist_ok=True)
    pred_path = out_dir / "predictions.jsonl"
    done = {}
    if pred_path.exists():
        for l in pred_path.read_text().splitlines():
            if l.strip():
                r = json.loads(l)
                done[r["id"]] = r

    todo = [r for r in rows if r["id"] not in done]
    if todo and a.gguf:
        from bahi.gguf_runtime import LlamaServer

        with LlamaServer(a.gguf, a.mmproj, max_pixels=max_pixels, log=out_dir / "llama-server.log") as srv:
            print(f"llama-server ready in {srv.load_seconds:.1f}s; {len(todo)} to run, {len(done)} cached", flush=True)
            peak = run_all(todo, done, pred_path, a, lambda img: srv.extract(img), srv.footprint_gb)
    elif todo:
        t0 = time.time()
        model, processor = M.load(a.model or M.BASE_MODEL, a.adapter)
        print(f"loaded in {time.time() - t0:.1f}s; {len(todo)} to run, {len(done)} cached", flush=True)
        import torch

        peak = run_all(todo, done, pred_path, a,
                       lambda img: M.extract(model, processor, img, max_pixels=max_pixels),
                       lambda: torch.mps.driver_allocated_memory() / 1e9)
    else:  # re-scoring cached predictions: keep the memory figure from the run that produced them
        old = out_dir / "metrics.json"
        peak = json.loads(old.read_text()).get("peak_mps_gb_this_process") if old.exists() else None
    score(rows, done, out_dir, a, max_pixels, peak)


def run_all(todo, done, pred_path, a, extract, mem_gb) -> float | None:
    """Run extraction over `todo`, appending each prediction as soon as it is done (so a crash loses one invoice)."""
    peak = None
    with pred_path.open("a") as f:
        for k, r in enumerate(todo, 1):
            img = Image.open(Path(a.data) / a.split / r["image"])
            ex = extract(img)
            rec = {"id": r["id"], "text": ex.text, "pred": ex.parsed, "seconds": ex.seconds,
                   "prompt_tokens": ex.prompt_tokens, "new_tokens": ex.new_tokens}
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            done[r["id"]] = rec
            print(f"[{k}/{len(todo)}] {r['id']} {ex.seconds:.1f}s parsed={ex.parsed is not None}", flush=True)
            if k % 10 == 1 or k == len(todo):  # sampling memory is cheap for MPS, ~1 s for `footprint`
                try:
                    m = mem_gb()
                    peak = m if peak is None or (m and m > peak) else peak
                except Exception:
                    pass
    return peak


def score(rows, done, out_dir, a, max_pixels, peak) -> None:
    scorer = Scorer()
    by_template: dict[str, Scorer] = {}
    failures, check_pass = [], 0
    for r in rows:
        p = done[r["id"]]
        ign = r.get("ignore", ())
        detail = scorer.add(p["pred"], r["target"], ign)
        by_template.setdefault(f'{r["template"]}/{r["capture"]}', Scorer()).add(p["pred"], r["target"], ign)
        if p["pred"] is not None and not checks.failures(p["pred"], today=date(2100, 1, 1)):
            check_pass += 1
        if not detail["whole_correct"] and len(failures) < 15:
            failures.append({"id": r["id"], "template": r["template"], "capture": r["capture"],
                             "wrong_fields": detail["wrong_fields"],
                             "pred": p["pred"], "true": r["target"]})
    secs = [done[r["id"]]["seconds"] for r in rows]
    toks = [done[r["id"]]["new_tokens"] for r in rows]
    summary = scorer.summary()
    summary.update({
        "name": a.name, "split": a.split, "adapter": a.adapter, "gguf": a.gguf, "max_pixels": max_pixels,
        "passes_all_gst_checks": check_pass / len(rows),
        "latency_s": {"mean": statistics.mean(secs), "median": statistics.median(secs), "max": max(secs)},
        "decode_tokens_per_s": sum(toks) / sum(secs),
        "peak_mps_gb_this_process": peak,
        "by_template_capture": {k: {"n": v.n_inv, "whole": v.summary()["whole_invoice_accuracy"],
                                    "header_mean_em": v.summary()["header_mean_exact_match"]}
                                for k, v in sorted(by_template.items())},
        "measured_on": date.today().isoformat(),
    })
    (out_dir / "metrics.json").write_text(json.dumps(summary, indent=1))
    (out_dir / "failures.json").write_text(json.dumps(failures, indent=1, ensure_ascii=False))
    f = summary["fields"]
    print(f"\n== {a.name} on {a.split} (n={len(rows)})")
    print(f"whole-invoice acc {summary['whole_invoice_accuracy']:.3f} | item F1 {summary['items']['f1']:.3f} | "
          f"parse fail {summary['json_parse_failure_rate']:.3f} | passes GST checks {summary['passes_all_gst_checks']:.3f}")
    print(f"latency mean {summary['latency_s']['mean']:.1f}s | {summary['decode_tokens_per_s']:.1f} tok/s")
    for k in sorted(f):
        print(f"  {k:22s} EM {f[k]['exact_match']:.3f}  F1 {f[k]['f1']:.3f}")


if __name__ == "__main__":
    main()
