import numpy as np
from track import load_track, DEFAULT_TRACK

# ---- The tunable knobs (search space) ----------------------------------
PARAM_NAMES = [
    "line_aggression",      # 0: straighter racing line through corners
    "grip_slow",            # 1: tyre grip used in slow (tight) corners
    "grip_fast",            # 2: tyre grip used in fast (open) corners
    "corner_threshold",     # 3: where "slow" vs "fast" corner is split
    "top_speed_cap",        # 4: top speed allowed on straights
    "brake_aggression",     # 5: how hard/late it brakes into corners
    "accel_aggression",     # 6: how hard it accelerates out of corners
    "entry_caution",        # 7: safety margin slowing corner entry (anti-spin)
]
N_PARAMS = len(PARAM_NAMES)

# The active track. Loaded at import; switchable with set_track().
_X, _Y, _S, _CURV, _TOTAL = load_track(DEFAULT_TRACK)
_TRACK_NAME = "Monza"


def set_track(csv_path, name=None):
    """Switch the active track. All lap_time calls afterwards use it."""
    global _X, _Y, _S, _CURV, _TOTAL, _TRACK_NAME
    _X, _Y, _S, _CURV, _TOTAL = load_track(csv_path)
    _TRACK_NAME = name or csv_path
    return _TRACK_NAME


def _simulate(settings, curvature, total, model_braking, mu):
    """Core lap-time calculation along a curvature profile."""
    p = np.clip(np.asarray(settings, dtype=float).ravel(), 0.0, 1.0)
    (line_aggression, grip_slow, grip_fast, corner_threshold,
     top_speed_cap, brake_aggression, accel_aggression, entry_caution) = p

    n = len(curvature)
    ds = total / n
    g = 9.81
    v_top = 90 * (0.5 + 0.5 * top_speed_cap)          # top speed cap (m/s)

    # a straighter racing line effectively opens up corners
    eff_curv = curvature * (1 - 0.45 * line_aggression)

    # split the track into "slow" (tight) and "fast" corners by curvature.
    # corner_threshold slides that boundary from 0.005 to 0.035 (1/m).
    threshold = 0.005 + 0.030 * corner_threshold
    grip_frac = np.where(eff_curv > threshold,
                         0.6 + 0.4 * grip_slow,       # tight corner
                         0.6 + 0.4 * grip_fast)       # fast corner / straight
    grip = mu * grip_frac

    # friction circle: max safe speed at each point
    v_corner = np.where(eff_curv > 1e-6,
                        np.sqrt(grip * g / np.maximum(eff_curv, 1e-6)),
                        v_top)
    # entry caution: MORE caution -> shave more speed off corners (safer, slower).
    # entry_caution=0 -> full commitment (1.0); entry_caution=1 -> cautious (0.85).
    v_corner *= (1.0 - 0.15 * entry_caution)
    v = np.minimum(v_corner, v_top)

    if model_braking:
        # HIGH FIDELITY: finite braking + acceleration around the closed lap
        a_brake = 8.0 + 10.0 * brake_aggression
        a_accel = 5.0 + 7.0 * accel_aggression
        for _ in range(2):
            for i in range(n - 1, -1, -1):
                nxt = (i + 1) % n
                v[i] = min(v[i], np.sqrt(v[nxt] ** 2 + 2 * a_brake * ds))
            for i in range(n):
                prv = (i - 1) % n
                v[i] = min(v[i], np.sqrt(v[prv] ** 2 + 2 * a_accel * ds))

    v = np.maximum(v, 1.0)
    lap = float(np.sum(ds / v))

    # ---- Safety: friction-circle spin risk (the downside of aggression) ----
    # A tyre shares its grip between cornering and braking. Committing a lot of
    # grip to tight corners (grip_slow) AND braking hard (brake_aggression) with
    # little safety margin (low entry_caution) overloads the tyre -> a spin,
    # which costs a big chunk of time. This makes aggression trade off vs risk.
    lateral = grip_slow             # grip committed in the tightest corners
    longitudinal = brake_aggression  # braking demand
    recklessness = 1.0 - entry_caution
    risk = np.sqrt(lateral ** 2 + longitudinal ** 2) / np.sqrt(2) + 0.15 * recklessness
    SAFE = 0.9
    spin_penalty = 80.0 * max(0.0, risk - SAFE)   # graded time penalty for a spin
    lap += spin_penalty

    return lap


def lap_time(settings):
    """ACCURATE, EXPENSIVE evaluation (full resolution + braking model)."""
    return _simulate(settings, _CURV, _TOTAL, model_braking=True, mu=1.05)


def lap_time_cheap(settings):
    """CHEAP, slightly-WRONG evaluation: coarser track, no braking model,
    optimistic grip (the sim-to-real gap)."""
    coarse = _CURV[::6]
    return _simulate(settings, coarse, _TOTAL, model_braking=False, mu=1.12)


def random_settings(rng, n=1):
    """Helper: n random settings in the unit cube."""
    return rng.random((n, N_PARAMS))


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    print(f"Track: {_TOTAL:.0f} m, {len(_CURV)} points, {N_PARAMS} tunable knobs\n")
    timid      = [0.0, 0.6, 0.6, 0.5, 0.5, 0.3, 0.3, 1.0]
    aggressive = [1.0, 1.0, 1.0, 0.5, 1.0, 1.0, 1.0, 0.0]
    print("timid setting      -> accurate:", round(lap_time(timid), 2), "s")
    print("aggressive setting -> accurate:", round(lap_time(aggressive), 2), "s")
    print("aggressive setting -> cheap   :", round(lap_time_cheap(aggressive), 2), "s")
    print("\n5 random settings (accurate lap times):")
    for x in random_settings(rng, 5):
        print("  ", np.round(x, 2), "->", round(lap_time(x), 2), "s")
