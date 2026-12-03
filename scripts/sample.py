"""Write stories with a trained PocketGPT model, streaming them word by word."""
import argparse

import torch

from pocketgpt.generate import generate_tokens, load_model
from pocketgpt.tokenizer import BPETokenizer


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", default="checkpoints/small/final_fp16.pt")
    p.add_argument("--prompt", default="Once upon a time")
    p.add_argument("--num-samples", type=int, default=3)
    p.add_argument("--max-new-tokens", type=int, default=400)
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--top-k", type=int, default=None)
    p.add_argument("--top-p", type=float, default=0.9)
    p.add_argument("--repetition-penalty", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()

    tok = BPETokenizer.load("assets/tokenizer_4096.json")
    model = load_model(args.checkpoint, args.device)
    prompt_ids = tok.encode(args.prompt)

    for n in range(args.num_samples):
        gen = torch.Generator().manual_seed(args.seed + n)
        print(f"\n--- story {n + 1} ---\n{args.prompt}", end="", flush=True)
        new_ids, shown = [], ""
        for token in generate_tokens(model, prompt_ids, args.max_new_tokens, args.temperature,
                                     args.top_k, args.top_p, args.repetition_penalty,
                                     eot_id=tok.eot_id, generator=gen):
            if token == tok.eot_id:
                break
            new_ids.append(token)
            text = tok.decode(new_ids)
            print(text[len(shown):], end="", flush=True)          # print only the new part
            shown = text
        print()


if __name__ == "__main__":
    main()