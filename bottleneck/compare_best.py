"""
compare_best.py — EXP3 vs FPOP at their best-per-sweep hyperparameters
on the bottleneck DAG (W=4), in two regimes (stationary Bernoulli |
Tsallis-INF §8 switching).

Vendored port of [grid/compare_best.py](../grid/compare_best.py) and
[parallel/compare_best.py](../parallel/compare_best.py) for the
bottleneck example. Picks come from visual inspection of the six sweeps
produced by [sweep_hyperparams.py](sweep_hyperparams.py):
  - [bandit_eta_sweep.png](figures/bandit/bandit_eta_sweep.png)        → EXP3 η=0.05
  - [bandit_gamma_sweep.png](figures/bandit/bandit_gamma_sweep.png)    → EXP3 γ=0.50
  - [bandit_beta_sweep.png](figures/bandit/bandit_beta_sweep.png)      → EXP3 β=0.20
  - [fpop_eta_sweep.png](figures/fpop/fpop_eta_sweep.png)              → FPOP η=0.08 (default; tight band)
  - [fpop_conf_delta_sweep.png](figures/fpop/fpop_conf_delta_sweep.png) → FPOP conf_δ=0.05 (default; tight band)
  - [fpop_slip_sweep.png](figures/fpop/fpop_slip_sweep.png)            → FPOP slip=0.0 (default; tight band)

Bottleneck EXP3 is edge-mode (György et al. estimator (1−ℓ+β)/q), so β
is a real knob — picks are taken jointly from the three independent
bandit sweeps. FPOP sweep families all show curves overlapping within
±std, so the picks default to the sweep-driver baseline.

Same stream construction and comparator as `sweep_hyperparams.py`
(best-fixed-path-in-hindsight on the realised loss stream).

Outputs a single 1×2 figure: bottleneck/figures/compare_best.png.
"""
import os, sys, time, math
import numpy as np

_here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _here)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from bandit_bottleneck import run_bandit, make_problem
from fpop_bottleneck   import run_fpop


# ---------------------------------------------------------------------------
T        = 5000
SEEDS    = 20
W        = 4

# Best EXP3 edge-mode params (per visual inspection of bandit_*_sweep.png).
EXP3_BEST = dict(eta=0.05, gamma=0.50, beta=0.20)
# Best FPOP params (per visual inspection of fpop_*_sweep.png — tight bands).
FPOP_BEST = dict(eta=0.08, conf_delta=0.05, slip=0.0)
# Environment gap held at the same default the sweep driver used.
GAP = 0.01

COL_EXP3 = "#c0392b"
COL_FPOP = "#1f6391"


# ---------------------------------------------------------------------------
PROB     = make_problem(W)
N_EDGES  = PROB['E']               # 4W = 16
OPT_MASK = PROB['M'][0].astype(bool)
assert OPT_MASK.sum() == 4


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
    e, _ = run_bandit(W=W, T=T, seed=seed, hypers=dict(EXP3_BEST),
                      losses_stream=losses)
    f = run_fpop(W=W, T=T, seed=seed, losses_stream=losses, **FPOP_BEST)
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
            label=f"EXP3 (η={EXP3_BEST['eta']}, γ={EXP3_BEST['gamma']}, "
                  f"β={EXP3_BEST['beta']})  "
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
    fig.suptitle(f"Bottleneck (W={W}): EXP3 vs FPOP at best-per-sweep "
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
    print(f"  Bottleneck (W={W}): EXP3 vs FPOP at best-per-sweep hyperparameters")
    print(f"  T={T}, seeds={SEEDS}, gap={GAP}")
    print(f"  EXP3 best: {EXP3_BEST}")
    print(f"  FPOP best: {FPOP_BEST}")
    print("=" * 72)

    es_sto, fs_sto = run_all(stochastic_stream, "stochastic")
    es_sw,  fs_sw  = run_all(switching_stream,  "switching")

    for label, es, fs in [("sto", es_sto, fs_sto), ("sw", es_sw, fs_sw)]:
        em = es.mean(0); fm = fs.mean(0)
        assert em.min() >= -1e-9, f"{label} EXP3 mean negative: {em.min():.3e}"
        assert fm.min() >= -1e-9, f"{label} FPOP mean negative: {fm.min():.3e}"
    print("  Sign sanity: both regimes have mean curves ≥ -1e-9")

    p = make_figure(es_sto, fs_sto, es_sw, fs_sw, "compare_best.png")
    print(f"  Saved: {p}")
