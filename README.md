# Lap-Time Tuning via Multi-Fidelity Bayesian Optimization

Tuning an autonomous race car's setup to minimize lap time — using **far fewer
expensive test runs** than standard methods.

A car has many tunable settings (racing line, braking, grip usage, ...). Each
setting's lap time is only known by *running* it, and real track runs are scarce,
risky, and costly. This project uses **multi-fidelity Bayesian optimization**: a
cheap, rough simulator scouts many settings for free, and a rare expensive/accurate
evaluation confirms only the best candidates.

## Headline result

![Multi-fidelity vs standard BO](results/mfbo_vs_bo_cost.png)

On the real Monza circuit, multi-fidelity BO reaches a good setup for **~34% less
evaluation cost** than standard (single-fidelity) Bayesian optimization, and it
beats random search comfortably. The saving holds across two very different real
tracks:

| Track | Character | Cost saving to reach a good setup |
|---|---|---|
| Monza | fast, long straights | **23%** |
| Budapest | twisty, technical | **37%** |

Fidelity correlation (cheap vs accurate ranking agreement): **Spearman 0.93** — the
cheap simulator is a trustworthy scout.

## How it works

1. **Track** — real circuit geometry (TUM racetrack database) is turned into
   curvature at every point.
2. **Simulator** — a friction-circle + braking model turns an 8-knob car setting
   into a lap time, with a spin penalty so aggression trades off against crash risk.
   Two fidelities: cheap (rough, free) and accurate (detailed, costly).
3. **Optimizers** — random search and standard Bayesian optimization (baselines),
   plus the multi-fidelity method (the contribution).
4. **Experiments** — reproduce every plot in `results/`.

## Repo layout

```
laptime-bo/
├── data/                 # real track CSVs (Monza, Budapest)
├── src/
│   ├── track.py          # load track -> curvature
│   ├── simulator.py      # setting -> lap time (2 fidelities + safety)
│   ├── optimizers.py     # random search + single-fidelity BO
│   ├── mfbo.py           # multi-fidelity BO (the contribution)
│   ├── check_fidelity.py # cheap vs accurate correlation
│   ├── run_baselines.py  # BO vs random
│   ├── run_mfbo.py       # multi-fidelity vs standard BO (headline)
│   └── run_multitrack.py # generalization across tracks
├── results/              # generated plots
└── requirements.txt
```

## Setup

```bash
python3 -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

## Reproduce

```bash
python src/track.py            # draws the track
python src/check_fidelity.py   # fidelity correlation
python src/run_baselines.py    # BO vs random
python src/run_mfbo.py         # headline: multi-fidelity vs standard BO
python src/run_multitrack.py   # across two tracks
```

Results are reproducible (fixed random seeds).

## Limitations (honest scope)

- The car model is a **simplified, controlled testbed** (no aerodynamics, tyre
  wear, or weight transfer) — interpretable, but not a full vehicle model.
- The "accurate" simulator stands in for a **real track test**; the method transfers
  unchanged to a real car, but deployment on hardware is future work.
- A **simple** multi-fidelity scheme (cheap scouting + rare confirmation); richer
  fidelity-fusion (e.g. co-kriging) could improve it further.

## License

MIT
