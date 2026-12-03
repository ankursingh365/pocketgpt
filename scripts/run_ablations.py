"""Train the ablation runs one after another (resumable). Each changes ONE thing vs scale_small.

    python scripts/run_ablations.py                      # all four
    python scripts/run_ablations.py abl_ctx256           # only some
"""
import subprocess
import sys
from pathlib import Path

# Identical to scale_small: small model, lr 1e-3, 4,750 steps x 32,768 tokens, warmup 250.
BASE = ["--model", "small", "--lr", "1e-3", "--max-steps", "4750", "--warmup-steps", "250"]

RUNS = [
    ("abl_learned_pos", ["--pos-encoding", "learned"]),
    ("abl_ctx256",      ["--block-size", "256", "--micro-batch", "128"]),     # same 32,768 tokens/step
    ("abl_vocab2048",   ["--data-dir", "data_v2048"]),
    ("abl_vocab8192",   ["--data-dir", "data_v8192", "--micro-batch", "32", "--grad-accum", "2"]),
]


def main() -> None:
    selected = sys.argv[1:]
    for run, extra in RUNS:
        if selected and run not in selected:
            continue
        ckpt_dir = Path("checkpoints") / run
        if (ckpt_dir / "final_fp16.pt").exists():
            print(f"[skip] {run} is already finished")
            continue
        cmd = [sys.executable, "scripts/train.py", "--run-name", run, *BASE, *extra]
        if (ckpt_dir / "latest.pt").exists():
            cmd.append("--resume")
        print("\n>>> " + " ".join(cmd), flush=True)

        proc = subprocess.Popen(cmd)
        try:
            proc.wait()
        except KeyboardInterrupt:
            print("\nWaiting for the training process to save its checkpoint...")
            proc.wait()
            print("Stopped. Run this script again to resume.")
            return

        if not (ckpt_dir / "final_fp16.pt").exists():
            print(f"{run} did not finish. Run this script again to resume.")
            return
        (ckpt_dir / "latest.pt").unlink(missing_ok=True)
        print(f"[done] {run}")


if __name__ == "__main__":
    main()