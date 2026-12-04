"""Honest test of the scaling law: fit on tiny..large only, predict xl, compare with the real result."""
import json
import math
from pathlib import Path

import numpy as np


def fit_with_floor(N: np.ndarray, L: np.ndarray) -> tuple[float, float, float]:
    """L = E + A * N^-alpha, fitted by trying many E and fitting a line in log space for each."""
    best = None
    for E in np.linspace(0.0, L.min() - 1e-3, 2000):
        slope, intercept = np.polyfit(np.log(N), np.log(L - E), 1)
        err = float(np.mean((E + np.exp(intercept) * N ** slope - L) ** 2))
        if best is None or err < best[0]:
            best = (err, E, math.exp(intercept), -slope)
    return best[1], best[2], best[3]


def main() -> None:
    runs = json.loads(Path("results/scaling_fit.json").read_text())["runs"]
    N = np.array([r["params_non_embedding"] for r in runs], dtype=float)
    L = np.array([r["val_loss"] for r in runs])

    E, A, alpha = fit_with_floor(N[:-1], L[:-1])                     # tiny, small, medium, large
    pred_floor = E + A * N[-1] ** (-alpha)
    slope, intercept = np.polyfit(np.log(N[:-1]), np.log(L[:-1]), 1)  # pure power law, 2 parameters
    pred_pure = math.exp(intercept) * N[-1] ** slope

    out = {"actual_xl_loss": round(float(L[-1]), 4),
           "with_floor": {"E": round(E, 4), "A": round(A, 3), "alpha": round(alpha, 4),
                          "predicted_xl": round(pred_floor, 4),
                          "error_pct": round((pred_floor / L[-1] - 1) * 100, 2)},
           "pure_power_law": {"alpha": round(-slope, 4), "predicted_xl": round(pred_pure, 4),
                              "error_pct": round((pred_pure / L[-1] - 1) * 100, 2)}}
    print(json.dumps(out, indent=2))
    Path("results/scaling_holdout.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()