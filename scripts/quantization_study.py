"""Post-training quantization of the xl model: quality vs storage, from 16 bits down to 2."""
import copy
import json
import math
import os
from pathlib import Path

import matplotlib.pyplot as plt
import torch

from pocketgpt.evaluation import evaluate_loss
from pocketgpt.generate import generate_text, load_model
from pocketgpt.quantize import fake_quantize_, load_int8, save_int8
from pocketgpt.tokenizer import BPETokenizer

CKPT = Path("checkpoints/scale_xl/final_fp16.pt")
SETTINGS = [("int8 per-channel", 8, None), ("int6 per-channel", 6, None), ("int4 per-channel", 4, None),
            ("int4 group-64", 4, 64), ("int3 group-64", 3, 64), ("int2 group-64", 2, 64)]


def main() -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    meta = json.loads(Path("data/meta.json").read_text())
    to_bpc = lambda loss: loss / (meta["valid"]["chars"] / meta["valid"]["tokens"]) / math.log(2)
    tok = BPETokenizer.load("assets/tokenizer_4096.json")
    evaluate = lambda m: evaluate_loss(m, "data/valid.bin", 512, device=device, use_bf16=False)

    base = load_model(str(CKPT), device)
    base_loss = evaluate(base)
    rows = [{"setting": "fp16 (reference)", "bits": 16, "val_loss": round(base_loss, 4),
             "bits_per_char": round(to_bpc(base_loss), 4), "loss_increase_pct": 0.0,
             "size_mb": round(base.num_params() * 2 / 1e6, 2)}]
    samples = {"fp16 (reference)": base}

    for label, bits, group in SETTINGS:
        model = copy.deepcopy(base)
        size = fake_quantize_(model, bits, group)
        loss = evaluate(model)
        rows.append({"setting": label, "bits": bits, "val_loss": round(loss, 4),
                     "bits_per_char": round(to_bpc(loss), 4),
                     "loss_increase_pct": round((loss / base_loss - 1) * 100, 2),
                     "size_mb": round(sum(size.values()) / 1e6, 2)})
        print(rows[-1])
        if label in ("int4 group-64", "int2 group-64"):
            samples[label] = model

    # A REAL int8 file: save, measure, reload, evaluate.
    int8_path = CKPT.with_name("final_int8.pt")
    save_int8(base, int8_path)
    int8_loss = evaluate(load_int8(int8_path, device))
    real = {"fp16_file_mb": round(os.path.getsize(CKPT) / 1e6, 2),
            "int8_file_mb": round(os.path.getsize(int8_path) / 1e6, 2),
            "int8_reloaded_val_loss": round(int8_loss, 4)}
    print(real)
    Path("results/quantization.json").write_text(json.dumps({"settings": rows, "real_int8_file": real}, indent=2))

    # Same prompt and seed for the reference, int4 and int2 models.
    md = ["# Quantization: same prompt, same seed\n"]
    for label, m in samples.items():
        text = generate_text(m, tok, "Once upon a time", max_new_tokens=200, temperature=0.8, top_p=0.9,
                             generator=torch.Generator().manual_seed(0))
        md.append(f"## {label}\n\n{text}\n")
    Path("results/quantization_samples.md").write_text("\n".join(md), encoding="utf-8")

    # Plot: size vs quality.
    plt.figure(figsize=(7.5, 4.8))
    plt.plot([r["size_mb"] for r in rows], [r["bits_per_char"] for r in rows], "o")
    for r in rows:
        plt.annotate(r["setting"], (r["size_mb"], r["bits_per_char"]), textcoords="offset points", xytext=(5, 5))
    plt.axhline(rows[0]["bits_per_char"], color="gray", linestyle=":", label="fp16 reference")
    plt.xscale("log")
    plt.xlabel("Model storage (MB, log)"); plt.ylabel("Validation bits per character")
    plt.title("Post-training quantization of the 26M-param model")
    plt.grid(alpha=0.3, which="both"); plt.legend(); plt.tight_layout()
    plt.savefig("results/quantization.png", dpi=150)
    print("Saved results/quantization.json, results/quantization.png, results/quantization_samples.md")


if __name__ == "__main__":
    main()