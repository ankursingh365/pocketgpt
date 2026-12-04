"""Redraw results/quantization.png from results/quantization.json as a readable bar chart."""
import json
from pathlib import Path

import matplotlib.pyplot as plt

data = json.loads(Path("results/quantization.json").read_text())
ref = data["settings"][0]
rows = data["settings"][1:]                                    # everything except the fp16 reference

labels = [f"{r['setting']}  ({r['size_mb']:.1f} MB)" for r in rows][::-1]
values = [max(r["loss_increase_pct"], 0.005) for r in rows][::-1]   # log scale can't show 0

fig, ax = plt.subplots(figsize=(8.5, 4.2))
bars = ax.barh(labels, values, color=["#C44E52" if v > 50 else "#4C72B0" for v in values])
for bar, v in zip(bars, values):
    ax.text(v * 1.15, bar.get_y() + bar.get_height() / 2, f"+{v:.2f}%", va="center", fontsize=9)
ax.set_xscale("log")
ax.set_xlim(0.003, 3000)
ax.set_xlabel("Validation loss increase vs fp16 (%, log scale)")
ax.set_title(f"Post-training quantization of the 26M-param model (fp16 reference: {ref['size_mb']:.1f} MB)")
ax.grid(axis="x", alpha=0.3, which="both")
plt.tight_layout()
plt.savefig("results/quantization.png", dpi=150)
print("Saved results/quantization.png")