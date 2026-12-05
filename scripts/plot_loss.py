"""Plot train (smoothed) and val loss for a run: python scripts/plot_loss.py runs/lora-r16"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

run = Path(sys.argv[1])
recs = [json.loads(l) for l in (run / "log.jsonl").read_text().splitlines() if l.strip()]
tr = [r for r in recs if "loss" in r]
va = [r for r in recs if "val_loss" in r]
k = 10
smooth = [sum(x["loss"] for x in tr[max(0, i - k + 1): i + 1]) / len(tr[max(0, i - k + 1): i + 1]) for i in range(len(tr))]
fig, ax = plt.subplots(figsize=(7, 4))
ax.plot([r["step"] for r in tr], [r["loss"] for r in tr], color="#9db4d6", lw=0.8, label="train (per step)")
ax.plot([r["step"] for r in tr], smooth, color="#1f4e8c", lw=2, label=f"train ({k}-step mean)")
if va:
    ax.plot([r["step"] for r in va], [r["val_loss"] for r in va], "o-", color="#c0392b", lw=2, label="val (40 invoices)")
ax.set_yscale("log")
ax.set_xlabel("optimizer step (8 invoices each)")
ax.set_ylabel("cross-entropy on answer tokens")
ax.set_title(run.name)
ax.grid(alpha=0.3)
ax.legend()
fig.tight_layout()
fig.savefig(run / "loss.png", dpi=130)
print("wrote", run / "loss.png")
