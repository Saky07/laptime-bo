"""
Sweep comparison: how few EXPENSIVE (high-fidelity) evaluations does multi-fidelity
BO need to match what a brute-force sweep finds?

Reports, reproducibly (fixed seeds):
  - the best lap found by a large random sweep (all high-fidelity),
  - how many evaluations a grid sweep would take (k values per parameter),
  - the number of high-fidelity evaluations multi-fidelity BO needs to come within
    1% of the sweep's best, across seeds (median + how often it gets there).

Writes the numbers to results/sweep_comparison.txt so the claim is reproducible.
"""

import os
import numpy as np

from paths import RESULTS
from simulator import lap_time, N_PARAMS
from mfbo import multi_fidelity_bo

# --- 1. Brute-force sweep (all high-fidelity) as the ground-truth reference ----
N_SWEEP = 4000
sweep_rng = np.random.default_rng(0)
Xs = sweep_rng.random((N_SWEEP, N_PARAMS))
ys = np.array([lap_time(x) for x in Xs])
t_star = float(ys.min())

# --- 2. What a grid sweep would cost (for context) ----------------------------
grid_counts = {k: k ** N_PARAMS for k in (4, 5)}

# --- 3. High-fidelity evals multi-fidelity BO needs to come within 1% ----------
N_SEEDS = 12
target = t_star * 1.01
needed = []
for seed in range(N_SEEDS):
    _, best = multi_fidelity_bo(np.random.default_rng(seed))
    hf = np.arange(1, len(best) + 1)          # one accurate confirmation per round
    hit = np.where(best <= target)[0]
    needed.append(hf[hit[0]] if len(hit) else np.nan)
needed = np.array(needed, dtype=float)
reached = ~np.isnan(needed)

median_hf = float(np.nanmedian(needed))
mean_hf = float(np.nanmean(needed))
frac = float(reached.mean())

lines = [
    "SWEEP COMPARISON (reproducible, fixed seeds)",
    "-------------------------------------------------",
    f"Parameters (dimensions):            {N_PARAMS}",
    f"Random sweep size (all high-fid.):  {N_SWEEP} evaluations",
    f"Best lap found by the sweep:        {t_star:.2f} s",
    f"Grid sweep would need:              {grid_counts[4]:,} evals (4/param)"
    f"  |  {grid_counts[5]:,} evals (5/param)",
    "",
    f"Multi-fidelity BO to match (<=1% of sweep best, {t_star*1.01:.2f} s):",
    f"  high-fidelity evals: median {median_hf:.0f}, mean {mean_hf:.1f}",
    f"  reached the 1% target in {frac*100:.0f}% of {N_SEEDS} seeds",
    "",
    "Interpretation: multi-fidelity BO matches a brute-force sweep's best setup",
    f"using ~{median_hf:.0f} expensive runs, versus {grid_counts[4]:,}+ for a grid sweep.",
]
report = "\n".join(lines)
print(report)

out = os.path.join(RESULTS, "sweep_comparison.txt")
with open(out, "w") as f:
    f.write(report + "\n")
print(f"\nsaved {out}")
