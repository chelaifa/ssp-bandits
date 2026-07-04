"""
Hyperparameter sweep driver for the parallel-paths example — port of
[grid/sweep_hyperparams.py](../grid/sweep_hyperparams.py). Single driver,
SWEEPS table, 1×2 panels per figure (stationary Bernoulli | Tsallis-INF
§8 mode-switching).

Structural differences vs the grid driver:
  - EXP3 here is **path-level** ([bandit_parallel.run_bandit](bandit_parallel.py)
    with mode="path") — the canonical algorithm for the disjoint-paths
    example, matching [compare_parallel.py](compare_parallel.py) and
    [compare_policy_regret.py](compare_policy_regret.py). Path-level EXP3
    has no β knob, so the η and γ sweeps are done on path-mode. For
    completeness, the β sweep is run on **edge-level** semi-bandit
    ([bandit_parallel.run_bandit](bandit_parallel.py) with mode="edge"),
    which uses the György-style (1 − ℓ + β)/q estimator where β is the
    exploration-floor knob.
  - Parallel FPOP exposes **conf_delta** for the optimism-radius
    confidence (the rename of grid's `delta`), and uses `delta` for the
    stochastic env-gap (the analogue of grid's `gap`). The SWEEPS table
    sweeps `conf_delta` accordingly.
  - Loss streams (not reward streams) are passed via `loss_stream=` —
    parallel originals consume losses directly.

Both algorithms see the SAME shared per-edge loss stream per seed, so
EXP3/FPOP magnitudes are directly comparable.

Usage:
    python3 sweep_hyperparams.py                # run all sweeps
    python3 sweep_hyperparams.py --only eta     # only eta sweeps
    python3 sweep_hyperparams.py --only conf_delta slip
"""

import os
import sys
import time
import math
import argparse

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bandit_parallel import run_bandit, make_parallel
from fpop_parallel   import run_fpop


HERE       = os.path.dirname(os.path.abspath(__file__))
BANDIT_DIR = os.path.join(HERE, "figures", "bandit")
FPOP_DIR   = os.path.join(HERE, "figures", "fpop")

K          = 20
L          = 6
T_DEFAULT  = 5000
GAP        = 0.01    # tiny env-gap so noise dominates (matches grid driver)

# Bandit path-mode: only eta and gamma are real knobs (no beta).
BANDIT_BASE = dict(K=K, L=L, T=T_DEFAULT, delta=GAP, mode="path",
                   eta=None, gamma=None)
# Parallel FPOP: explicit eta=0.08 (default is auto sqrt(log K / T) * 0.8 ≈
# 0.0196 at T=5000, K=20 — but we anchor to 0.08 so the eta=0.08 row in
# fpop_eta_sweep is the central reference, comparable to grid's row at
# η=0.08).
FPOP_BASE   = dict(K=K, L=L, T=T_DEFAULT, delta=GAP, slip=0.0,
                   eta=0.08, conf_delta=0.05)

COLORS      = ["#e74c3c", "#3498db", "#2ecc71", "#9b59b6"]


# ---------------------------------------------------------------------------
# Edge layout: column k*L+d corresponds to the d-th edge of path k.
# Path 0 is canonical optimum; OPT_MASK marks its L edges.
# ---------------------------------------------------------------------------
PROB     = make_parallel(K, L)
N_EDGES  = PROB['E']
OPT_MASK = (np.arange(N_EDGES) // L) == 0
assert OPT_MASK.sum() == L


def stochastic_stream(seed, T, gap):
    """Stationary Bernoulli losses, μ_loss = 0.5 - gap/2 on opt edges
    (lower loss = better) and 0.5 + gap/2 elsewhere. Variance ≈ 1/4 on
    every edge, regardless of gap."""
    rng = np.random.default_rng(seed)
    mu_loss = np.where(OPT_MASK, 0.5 - gap / 2, 0.5 + gap / 2)
    return (rng.random((T, N_EDGES)) < mu_loss).astype(float)


def switching_stream(seed, T, gap):
    """Tsallis-INF §8 mode-switching with FLIPPING opt — schedule
    200 × 1.6. Mode 0: opt loss-mean = 0.5 − gap/2 (opt better).
    Mode 1: opt loss-mean = 0.5 + gap/2 (opt worse, anti-opt better).
    Forces both algorithms to re-learn after every switch — FPOP can no
    longer lock onto path 0 and trivially zero its regret. The
    best-fixed-path-in-hindsight comparator stays well-defined per
    realisation."""
    rng = np.random.default_rng(seed + 99_991)
    losses = np.zeros((T, N_EDGES), dtype=float)
    sw_dur = 200; sw_at = sw_dur; mode = 0
    for t in range(T):
        if (t + 1) > sw_at:
            mode  = 1 - mode
            sw_dur = int(math.ceil(sw_dur * 1.6))
            sw_at += sw_dur
        if mode == 0:
            mu = np.where(OPT_MASK, 0.5 - gap / 2, 0.5 + gap / 2)
        else:
            mu = np.where(OPT_MASK, 0.5 + gap / 2, 0.5 - gap / 2)
        losses[t] = (rng.random(N_EDGES) < mu).astype(float)
    return losses


# (algo, param, values, labels, seeds, outdir, outfile, base_override)
# Bandit path-mode: η, γ. Bandit edge-mode: β (only the edge-level
# semi-bandit variant exposes β as an exploration-floor knob —
# (1 − ℓ + β)/q estimator; the path-mode K-armed EXP3 has none).
# FPOP:   η, conf_delta, slip.
SWEEPS = [
    ("bandit", "eta",   [0.001, 0.01, 0.05, 0.20],
        ["η=0.001 (very small)", "η=0.01 (small)",
         "η=0.05 (moderate)", "η=0.20 (large)"],
        20, BANDIT_DIR, "bandit_eta_sweep.png", None),
    ("bandit", "gamma", [0.01, 0.077, 0.20, 0.50],
        ["γ=0.01 (low)", "γ=0.077", "γ=0.20 (high)", "γ=0.50 (very high)"],
        20, BANDIT_DIR, "bandit_gamma_sweep.png", None),
    # Edge-mode β sweep: route through edge-level semi-bandit (the only
    # variant where β is a knob). η/γ stay at the edge-mode defaults
    # (η=0.007, γ=0.077, β=0.007 — see bandit_parallel.run_bandit edge branch).
    ("bandit", "beta",  [0.001, 0.007, 0.05, 0.20],
        ["β=0.001 (very small)", "β=0.007 (default)",
         "β=0.05 (moderate)", "β=0.20 (large)"],
        20, BANDIT_DIR, "bandit_beta_sweep.png",
        dict(mode="edge", eta=None, gamma=None)),
    ("fpop",   "eta",   [0.02, 0.08, 0.20, 0.50],
        ["η=0.02 (small)", "η=0.08 (default)",
         "η=0.20 (large)", "η=0.50 (very large)"],
        10, FPOP_DIR,   "fpop_eta_sweep.png", None),
    ("fpop",   "conf_delta", [0.005, 0.05, 0.20, 0.50],
        ["conf_δ=0.005", "conf_δ=0.05 (default)",
         "conf_δ=0.20", "conf_δ=0.50"],
        10, FPOP_DIR,   "fpop_conf_delta_sweep.png", None),
    ("fpop",   "slip",  [0.0, 0.05, 0.15, 0.30],
        ["slip=0.0 (default)", "slip=0.05",
         "slip=0.15", "slip=0.30"],
        10, FPOP_DIR,   "fpop_slip_sweep.png", None),
]


def avg_curve(algo, param, value, switching, seeds, T, base_override=None):
    """Build the shared loss stream once per seed and feed it to the
    runner under sweep. Comparator (best-fixed-path-in-hindsight on the
    realised stream) is built into both run_bandit and run_fpop, so the
    returned regret arrays are directly stack-averageable.

    `base_override` lets a sweep row swap selected base kwargs (e.g.
    flip the bandit to edge-mode for the β sweep)."""
    base        = BANDIT_BASE if algo == "bandit" else FPOP_BASE
    if base_override:
        base = {**base, **base_override}
    env_gap_key = "delta"
    env_gap     = value if param == env_gap_key else GAP
    make_stream = switching_stream if switching else stochastic_stream

    curves = []
    for s in range(seeds):
        loss_stream = make_stream(s, T, env_gap)
        kw = {**base, "T": T, param: value, "seed": s,
              "loss_stream": loss_stream}
        if algo == "bandit":
            curves.append(run_bandit(**kw))
        else:
            curves.append(run_fpop(**kw))
    arr = np.stack(curves)
    return arr.mean(0), arr.std(0)


def make_figure(algo, param, values, labels, seeds, outdir, outfile,
                base_override=None):
    T = (BANDIT_BASE if algo == "bandit" else FPOP_BASE)["T"]
    x = np.arange(1, T + 1)

    fig, axes = plt.subplots(1, 2, figsize=(14, 4.5))
    titles = ["Fixed stochastic env (Bernoulli)",
              "Switching adversarial env (Tsallis-INF §8)"]

    for ax, switching, title in zip(axes, [False, True], titles):
        for v, lbl, c in zip(values, labels, COLORS):
            m, s = avg_curve(algo, param, v, switching, seeds, T,
                             base_override=base_override)
            ax.plot(x, m, color=c, lw=1.6, label=lbl)
            ax.fill_between(x, m - s, m + s, color=c, alpha=0.15)
        ax.axhline(0, color="k", lw=0.5, ls=":")
        ax.set_xlabel("t")
        ax.set_ylabel("Cumulative regret")
        ax.set_title(title)
        ax.legend(loc="upper left", fontsize=8)
        ax.grid(alpha=0.3)

    fig.suptitle(f"{algo.upper()} on parallel paths (K={K}, L={L}): "
                 f"effect of {param} on regret "
                 "(other params fixed, shared loss stream per seed)",
                 fontweight="bold")
    fig.tight_layout()

    os.makedirs(outdir, exist_ok=True)
    path = os.path.join(outdir, outfile)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--only", nargs="*", default=None,
                   help="Run only sweeps whose param matches "
                        "(e.g. --only eta gamma).")
    args = p.parse_args()

    for sweep in SWEEPS:
        algo, param = sweep[0], sweep[1]
        if args.only and param not in args.only:
            continue
        t0 = time.time()
        path = make_figure(*sweep)
        dt = time.time() - t0
        print(f"[{dt:6.1f}s] wrote {path}")
