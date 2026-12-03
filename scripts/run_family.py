"""Train the whole model family one after another (resumable).

    python scripts/run_family.py                  # all five models
    python scripts/run_family.py tiny small       # only some of them
"""
import subprocess
import sys
from pathlib import Path

MAX_STEPS = 4750          # 4,750 steps x 32,768 tokens = 155.6M tokens = one pass over the training data

# model, micro-batch, grad-accum, learning rate (~1e-3 * sqrt(192 / d_model))
RUNS = [
    ("tiny",   64, 1, 1.2e-3),
    ("small",  64, 1, 1.0e-3),
    ("medium", 32, 2, 8.5e-4),
    ("large",  32, 2, 7.0e-4),
    ("xl",     32, 2, 6.5e-4),
]


def main() -> None:
    selected = sys.argv[1:]
    for model, micro, accum, lr in RUNS:
        if selected and model not in selected:
            continue
        run = f"scale_{model}"
        ckpt_dir = Path("checkpoints") / run
        if (ckpt_dir / "final_fp16.pt").exists():
            print(f"[skip] {run} is already finished")
            continue

        cmd = [sys.executable, "scripts/train.py", "--model", model, "--run-name", run,
               "--micro-batch", str(micro), "--grad-accum", str(accum), "--lr", str(lr),
               "--max-steps", str(MAX_STEPS), "--warmup-steps", "250"]
        if (ckpt_dir / "latest.pt").exists():
            cmd.append("--resume")
        print("\n>>> " + " ".join(cmd), flush=True)

        proc = subprocess.Popen(cmd)
        try:
            proc.wait()
        except KeyboardInterrupt:
            # Ctrl+C reaches the training process too; give it time to save its checkpoint.
            print("\nWaiting for the training process to save its checkpoint...")
            proc.wait()
            print("Stopped. Run this script again to resume.")
            return

        if not (ckpt_dir / "final_fp16.pt").exists():
            print(f"{run} did not finish. Run this script again to resume.")
            return
        (ckpt_dir / "latest.pt").unlink(missing_ok=True)      # free ~0.3 GB; final weights are kept
        print(f"[done] {run}")


if __name__ == "__main__":
    main()