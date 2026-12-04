"""Find well-known attention-head types in every model size, and draw attention patterns of xl."""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

from pocketgpt.generate import load_model
from pocketgpt.interpret import forward_with_attention, head_scores
from pocketgpt.tokenizer import BPETokenizer

MODELS = ["tiny", "small", "medium", "large", "xl"]
EXAMPLE = "Lily had a red ball. She gave it to Tom because he was sad. Tom smiled and said thank you to Lily."


def best_head(matrix: torch.Tensor) -> tuple[int, int]:
    layer, head = divmod(int(matrix.argmax()), matrix.shape[1])
    return layer, head


def main() -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = BPETokenizer.load("assets/tokenizer_4096.json")
    text = np.memmap("data/valid.bin", dtype=np.uint16, mode="r")[: 8 * 256].astype(np.int64)
    text_tokens = torch.from_numpy(text).view(8, 256)

    summary, xl_scores, xl_model = {}, None, None
    for name in MODELS:
        model = load_model(f"checkpoints/scale_{name}/final_fp16.pt", device)
        s = head_scores(model, text_tokens, device=device)
        summary[name] = {
            "params": model.num_params(),
            "max_previous_token": round(float(s["previous_token"].max()), 3),
            "max_induction": round(float(s["induction"].max()), 3),
            "best_induction_head": best_head(s["induction"]),
            "max_first_token": round(float(s["first_token"].max()), 3),
            "repeat_loss_first_half": round(s["repeat_loss_first_half"], 3),
            "repeat_loss_second_half": round(s["repeat_loss_second_half"], 3),
        }
        print(name, summary[name])
        if name == "xl":
            xl_scores, xl_model = s, model

    # ---- Figure 1: every head of xl, scored for each behaviour
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    for ax, key, title in zip(axes, ["previous_token", "induction", "first_token"],
                              ["Previous-token score", "Induction score", "First-token score"]):
        im = ax.imshow(xl_scores[key].numpy(), cmap="viridis", vmin=0, vmax=1, aspect="auto")
        ax.set(title=f"xl: {title}", xlabel="Head", ylabel="Layer")
        fig.colorbar(im, ax=ax)
    plt.tight_layout(); plt.savefig("results/head_scores_xl.png", dpi=150); plt.close()

    # ---- Figure 2: induction (copying) across model sizes
    params = [summary[m]["params"] / 1e6 for m in MODELS]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))
    ax1.plot(params, [summary[m]["max_induction"] for m in MODELS], "o-")
    ax1.set(xscale="log", xlabel="Parameters (millions, log)", ylabel="Strongest induction score",
            title="Induction heads vs model size")
    ax2.plot(params, [summary[m]["repeat_loss_first_half"] for m in MODELS], "o-", label="1st copy (random)")
    ax2.plot(params, [summary[m]["repeat_loss_second_half"] for m in MODELS], "o-", label="2nd copy (copyable)")
    ax2.set(xscale="log", xlabel="Parameters (millions, log)", ylabel="Loss (nats/token)",
            title="In-context copying of a repeated random sequence")
    for ax in (ax1, ax2):
        ax.grid(alpha=0.3, which="both")
    ax2.legend(); plt.tight_layout(); plt.savefig("results/induction_by_size.png", dpi=150); plt.close()

    # ---- Figure 3: attention patterns of three xl heads on an example sentence
    ids = tok.encode(EXAMPLE)
    labels = [tok.token_str(i) for i in ids]
    _, maps = forward_with_attention(xl_model, torch.tensor([ids], device=device))
    panels = [("previous-token head", best_head(xl_scores["previous_token"])),
                (f"top induction score ({float(xl_scores['induction'].max()):.3f}): tracks 'ball'",
               best_head(xl_scores["induction"]))]
    words = [lab.strip() for lab in labels]
    if "She" in words and "Lily" in words:
        she, lily = words.index("She"), words.index("Lily")
        to_lily = torch.stack([m[0, :, she, lily] for m in maps]).cpu()   # (layer, head)
        layer, head = best_head(to_lily)
        panels.append((f"'She' -> 'Lily' ({to_lily.max():.2f})", (layer, head)))
        summary["pronoun_head_xl"] = {"layer": layer, "head": head, "weight": round(float(to_lily.max()), 3)}

    fig, axes = plt.subplots(1, len(panels), figsize=(7 * len(panels), 7))
    for ax, (title, (layer, head)) in zip(np.atleast_1d(axes), panels):
        ax.imshow(maps[layer][0, head].cpu().numpy(), cmap="Blues", vmin=0, vmax=1)
        ax.set_xticks(range(len(labels)), labels, rotation=90, fontsize=7)
        ax.set_yticks(range(len(labels)), labels, fontsize=7)
        ax.set_title(f"xl layer {layer}, head {head}: {title}")
        ax.set_xlabel("attends to (key)"); ax.set_ylabel("from (query)")
    plt.tight_layout(); plt.savefig("results/attention_examples.png", dpi=150); plt.close()

    Path("results/interpretability.json").write_text(json.dumps(summary, indent=2))
    print("Saved results/interpretability.json, head_scores_xl.png, induction_by_size.png, attention_examples.png")


if __name__ == "__main__":
    main()