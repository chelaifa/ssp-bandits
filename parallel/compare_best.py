"""
compare_best.py — EXP3 vs FPOP at their best-per-regime hyperparameters
on the parallel-paths DAG (K=20, L=6), in two regimes (stationary
Bernoulli | Tsallis-INF §8 switching).

Vendored port of [grid/compare_best.py](../grid/compare_best.py) for the
parallel example. Picks come from visual inspection of the five sweeps
produced by [sweep_hyperparams.py](sweep_hyperparams.py):
  - [bandit_eta_sweep.png](figures/bandit/bandit_eta_sweep.png)        → EXP3 η=0.05
  - [bandit_gamma_sweep.png](figures/bandit/bandit_gamma_sweep.png)    → EXP3 γ=0.077
  - [fpop_eta_sweep.png](figures/fpop/fpop_eta_sweep.png)              → FPOP η=0.20
  - [fpop_conf_delta_sweep.png](figures/fpop/fpop_conf_delta_sweep.png) → FPOP conf_δ=0.005
  - [fpop_slip_sweep.png](figures/fpop/fpop_slip_sweep.png)            → FPOP slip=0.30

Path-mode EXP3 has no β knob (unlike grid edge-mode EXP3), so only η and
γ are swept. Differences within each sweep family stay inside ±1 std of
each seed-average, so the picks reflect best mean-curve final regret,
not a statistically significant separation.

Same stream construction and comparator as `sweep_hyperparams.py` (best-
fixed-path-in-hindsight on the realised loss stream — stays ≥ 0 in
expectation, EXP3 and FPOP magnitudes directly comparable).

Outputs a single 1×2 figure: parallel/figures/compare_best.png.
"""
import os, sys, time, math
import numpy as np

_here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _here)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from bandit_parallel import run_bandit, make_parallel
from fpop_parallel   import run_fpop


# ---------------------------------------------------------------------------
T        = 5000
SEEDS    = 20
K        = 20
L        = 6

# Best EXP3 path-mode params (per visual inspection of bandit_*_sweep.png).
EXP3_BEST = dict(eta=0.05, gamma=0.077)
# Best FPOP params (per visual inspection of fpop_*_sweep.png).
FPOP_BEST = dict(eta=0.20, conf_delta=0.005, slip=0.30)
# Environment gap held at the same default the sweep driver used.
GAP = 0.01

COL_EXP3 = "#c0392b"
COL_FPOP = "#1f6391"


# ---------------------------------------------------------------------------
PROB     = make_parallel(K, L)
N_EDGES  = PROB['E']
OPT_MASK = (np.arange(N_EDGES) // L) == 0
assert OPT_MASK.sum() == L


def stochastic_stream(seed, T, gap):
    rng = np.random.default_rng(seed)
    mu_loss = np.where(OPT_MASK, 0.5 - gap / 2, 0.5 + gap / 2)
    return (rng.random((T, N_EDGES)) < mu_loss).astype(float)


def switching_stream(seed, T, gap):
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


def run_seed(seed, make_stream):
    losses = make_stream(seed, T, GAP)
    e = run_bandit(K=K, L=L, T=T, delta=GAP, mode="path", seed=seed,
                   loss_stream=losses, **EXP3_BEST)
    f = run_fpop(K=K, L=L, T=T, delta=GAP, seed=seed,
                 loss_stream=losses, **FPOP_BEST)
    return e, f


def run_all(make_stream, label):
    print(f"  [{label}] {SEEDS} seeds × T={T} ...", end=" ", flush=True)
    t0 = time.time()
    es, fs = [], []
    for s in range(SEEDS):
        e, f = run_seed(s, make_stream)
        es.append(e); fs.append(f)
    print(f"done in {time.time()-t0:.1f}s")
    return np.array(es), np.array(fs)


def _panel(ax, es, fs, title):
    x = np.arange(1, T + 1)
    em, esd = es.mean(0), es.std(0)
    fm, fsd = fs.mean(0), fs.std(0)
    ax.plot(x, em, color=COL_EXP3, lw=1.8,
            label=f"EXP3 (η={EXP3_BEST['eta']}, γ={EXP3_BEST['gamma']})  "
                  f"final={em[-1]:.0f}±{esd[-1]:.0f}")
    ax.fill_between(x, em - esd, em + esd, color=COL_EXP3, alpha=0.15)
    ax.plot(x, fm, color=COL_FPOP, lw=1.8,
            label=f"FPOP (η={FPOP_BEST['eta']}, conf_δ={FPOP_BEST['conf_delta']}, "
                  f"slip={FPOP_BEST['slip']})  "
                  f"final={fm[-1]:.0f}±{fsd[-1]:.0f}")
    ax.fill_between(x, fm - fsd, fm + fsd, color=COL_FPOP, alpha=0.15)
    ax.axhline(0, color="gray", lw=0.7, ls=":")
    ax.set_xlabel("Round t")
    ax.set_ylabel("Cumulative regret")
    ax.set_title(title, fontsize=11, fontweight="bold")
    ax.legend(fontsize=9, loc="upper left")
    ax.grid(alpha=0.3)


def make_figure(es_sto, fs_sto, es_sw, fs_sw, outfile):
    fig, axes = plt.subplots(1, 2, figsize=(18, 5.5), sharey=True)
    _panel(axes[0], es_sto, fs_sto,
           f"Stationary Bernoulli (gap={GAP})")
    _panel(axes[1], es_sw, fs_sw,
           f"Switching Bernoulli — Tsallis-INF §8 (gap={GAP})")
    fig.suptitle(f"Parallel paths (K={K}, L={L}): EXP3 vs FPOP at best-per-sweep "
                 f"params — mean ± std over {SEEDS} seeds, T={T}",
                 fontweight="bold", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.95))

    path = os.path.join(_here, "figures", outfile)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


if __name__ == "__main__":
    print("=" * 72)
    print(f"  Parallel paths (K={K}, L={L}): EXP3 vs FPOP at best-per-sweep hyperparameters")
    print(f"  T={T}, seeds={SEEDS}, gap={GAP}")
    print(f"  EXP3 best: {EXP3_BEST}")
    print(f"  FPOP best: {FPOP_BEST}")
    print("=" * 72)

    es_sto, fs_sto = run_all(stochastic_stream, "stochastic")
    es_sw,  fs_sw  = run_all(switching_stream,  "switching")

    p = make_figure(es_sto, fs_sto, es_sw, fs_sw, "compare_best.png")
    print(f"  Saved: {p}")
