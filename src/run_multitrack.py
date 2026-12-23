"""
Step 5: does the cost saving hold on MORE than one track?

Runs single-fidelity BO vs multi-fidelity BO on several real circuits, averaged
over seeds, and reports the cost saving on each. Proves it's not a Monza fluke.
Saves results/multitrack.png.
"""

import os
import numpy as np
import matplotlib.pyplot as plt

import simulator
from paths import RESULTS, DATA
from simulator import lap_time
from optimizers import single_fidelity_bo
from mfbo import multi_fidelity_bo, COST_ACCURATE

N_SEEDS = 12
# "good setup" = within 5% of the best lap time found on that track. We measure
# COST TO REACH A GOOD SETUP (the low-budget regime a real team cares about),
# not cost to match the absolute optimum -- near the optimum both methods have
# converged and the comparison becomes noise.
TARGET_FRACTION = 1.05

TRACKS = [
    ("Monza",    os.path.join(DATA, "Monza.csv")),
    ("Budapest", os.path.join(DATA, "Budapest.csv")),
]


def bo_cost_curve(rng, n_init=5, n_iter=35):
    best = single_fidelity_bo(lap_time, rng, n_init=n_init, n_iter=n_iter)
    cost = (n_init + np.arange(len(best))) * COST_ACCURATE
    return cost, best


def cost_to_reach(cost_axis, curves, target):
    out = []
    for c in curves:
        hit = np.where(c <= target)[0]
        out.append(cost_axis[hit[0]] if len(hit) else np.nan)
    return np.nanmean(out)


fig, axes = plt.subplots(1, len(TRACKS), figsize=(12, 5), sharey=False)
summary = []

for ax, (name, path) in zip(axes, TRACKS):
    simulator.set_track(path, name)          # switch the active track

    bo_best, mf_best = [], []
    bo_cost = mf_cost = None
    for seed in range(N_SEEDS):
        c_bo, b_bo = bo_cost_curve(np.random.default_rng(seed))
        c_mf, b_mf = multi_fidelity_bo(np.random.default_rng(seed))
        bo_cost, mf_cost = c_bo, c_mf
        bo_best.append(b_bo); mf_best.append(b_mf)
    bo_best = np.array(bo_best); mf_best = np.array(mf_best)

    # target = within 3% of the best lap time either method reached
    best_overall = min(bo_best.min(), mf_best.min())
    target = best_overall * TARGET_FRACTION
    bo_c = cost_to_reach(bo_cost, bo_best, target)
    mf_c = cost_to_reach(mf_cost, mf_best, target)
    saving = 100 * (1 - mf_c / bo_c)
    summary.append((name, bo_c, mf_c, saving))

    ax.plot(bo_cost, bo_best.mean(0), "g-o", ms=3, label="Single-fidelity BO")
    ax.plot(mf_cost, mf_best.mean(0), "b-s", ms=3, label="Multi-fidelity BO")
    ax.fill_between(bo_cost, bo_best.mean(0)-bo_best.std(0), bo_best.mean(0)+bo_best.std(0), color="g", alpha=0.15)
    ax.fill_between(mf_cost, mf_best.mean(0)-mf_best.std(0), mf_best.mean(0)+mf_best.std(0), color="b", alpha=0.15)
    ax.axhline(target, color="k", ls="--", alpha=0.4)
    ax.set_title(f"{name}: multi-fidelity reaches a good setup for {saving:.0f}% less cost")
    ax.set_xlabel("Accumulated cost (cheap=1, accurate=10)")
    ax.set_ylabel("Best lap time (s)")
    ax.legend(fontsize=8)

fig.suptitle(f"Multi-fidelity vs single-fidelity BO across real tracks (mean over {N_SEEDS} seeds)")
fig.tight_layout(rect=[0, 0, 1, 0.96])
fig.savefig(os.path.join(RESULTS, "multitrack.png"), dpi=130)

print("Cost to reach a good setup (within 5% of best lap time):")
for name, bo_c, mf_c, saving in summary:
    print(f"  {name:10s}  single-fidelity={bo_c:6.0f}   multi-fidelity={mf_c:6.0f}   saving={saving:4.0f}%")
print("saved results/multitrack.png")
