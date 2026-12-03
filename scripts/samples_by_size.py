"""The same prompt and random seed for every model size, to see quality improve with scale."""
from pathlib import Path

import torch

from pocketgpt.generate import generate_text, load_model
from pocketgpt.tokenizer import BPETokenizer

MODELS = ["tiny", "small", "medium", "large", "xl"]
PROMPTS = ["Once upon a time", "Tom found a tiny dragon in his garden."]


def main() -> None:
    tok = BPETokenizer.load("assets/tokenizer_4096.json")
    lines = ["# Same prompt, same seed, five model sizes\n",
             "Settings: temperature 0.8, top-p 0.9, repetition penalty 1.1, seed 0\n"]
    for prompt in PROMPTS:
        lines.append(f"\n## Prompt: \"{prompt}\"\n")
        for m in MODELS:
            model = load_model(f"checkpoints/scale_{m}/final_fp16.pt", "cpu")
            text = generate_text(model, tok, prompt, max_new_tokens=300, temperature=0.8, top_p=0.9,
                                 repetition_penalty=1.1, generator=torch.Generator().manual_seed(0))
            lines.append(f"### {m} ({model.num_params() / 1e6:.1f}M params)\n\n{text}\n")
            print(f"--- {m} ---\n{text}\n")
    Path("results/samples_by_size.md").write_text("\n".join(lines), encoding="utf-8")
    print("Saved results/samples_by_size.md")


if __name__ == "__main__":
    main()