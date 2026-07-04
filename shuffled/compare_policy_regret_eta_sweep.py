"""
compare_policy_regret_eta_sweep.py — FPOP η ablation under the
leader-punishing per-edge EMA adversary on the shuffled-paths DAG
(K=2, L=8).

Same adversary, comparator, α grid, T/seeds as
[compare_policy_regret.py](compare_policy_regret.py). The single
difference: we sweep FPOP's η and lay out the result as a (η × α) grid —
one row per η, one column per α — with EXP3 overlaid in each panel.

Mirrors [bottleneck/compare_policy_regret_eta_sweep.py](../bottleneck/compare_policy_regret_eta_sweep.py).

Outputs the figure to shuffled/figures/policy_regret_eta_sweep.png.
"""
import sys, os, time
import numpy as np

_here = os.path.dirname(os.path.abspath(__file__))
_root = os.path.dirname(_here)
sys.path.insert(0, os.path.join(_root, "grid"))
sys.path.insert(0, _here)

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from bandit_shuffled_adv import run_bandit
from fpop_shuffled_adv   import run_fpop
from bandit_shuffled     import make_shuffled
from fpop_shuffled       import build_sa_order
from adv_adversary       import AdaptiveAdversary
from policy_regret       import (RecordingAdversary,
                                 reconstruct_cum_alg_loss,
                                 realized_min_path_loss)


# ---------------------------------------------------------------------------
T          = 10000
SEEDS      = 8
K          = 2
L          = 8
ETA_ADV    = 0.01
ALPHAS     = [0.0, 0.1, 0.25, 0.5, 1.0]
ETAS_FPOP  = [0.005, 0.01, 0.02, 0.05, 2.0]
DELTA_FPOP = 0.05

V_FIXED = 1.0 / 12.0
C_BERN  = 2.0 * np.sqrt(V_FIXED)

COL_EXP3 = "#c0392b"
COL_FPOP = "#1f6391"

BANDIT_HYP = dict(eta=0.015, gamma=0.10, beta=0.007)


# ---------------------------------------------------------------------------
PROB     = make_shuffled(K, L)
N_EDGES  = PROB['E']
M_SA     = PROB['M'].astype(float)
SA_ORDER = build_sa_order(K, L)
assert len(SA_ORDER) == N_EDGES


def base_bernoulli_stream(seed):
    rng = np.random.default_rng(seed)
    bern01 = (rng.random((T, N_EDGES)) < 0.5).astype(float)
    return 0.5 + (bern01 - 0.5) * C_BERN


def run_seed(seed, alpha):
    base = base_bernoulli_stream(seed)

    rec_e = RecordingAdversary(AdaptiveAdversary(base, alpha=alpha,
                                                  eta_adv=ETA_ADV), T=T)
    run_bandit(K=K, L=L, T=T, seed=seed, hypers=BANDIT_HYP,
               reward_stream=rec_e)
    cum_e = reconstruct_cum_alg_loss(rec_e.realized, rec_e.chosen)
    L_e   = realized_min_path_loss(rec_e.realized, M_SA)
    exp3_curve = cum_e - L_e

    fpop_curves = {}
    for eta_f in ETAS_FPOP:
        rec_f = RecordingAdversary(AdaptiveAdversary(base, alpha=alpha,
                                                      eta_adv=ETA_ADV), T=T)
        run_fpop(K=K, L=L, T=T, slip=0.0, seed=seed,
                 eta=eta_f, conf_delta=DELTA_FPOP,
                 reward_stream=rec_f, sa_order=SA_ORDER)
        cum_f = reconstruct_cum_alg_loss(rec_f.realized, rec_f.chosen)
        L_f   = realized_min_path_loss(rec_f.realized, M_SA)
        fpop_curves[eta_f] = cum_f - L_f
    return exp3_curve, fpop_curves


# ---------------------------------------------------------------------------
if __name__ == "__main__":
    print("=" * 72)
    print(f"  FPOP η ablation under adaptive adversary  "
          f"(K={K}, L={L}, P={PROB['P']}, T={T}, seeds={SEEDS}, "
          f"eta_adv={ETA_ADV})")
    print(f"  base = per-edge Bernoulli var=1/12 (c_B={C_BERN:.3f}), gap=0")
    print(f"  alphas     = {ALPHAS}")
    print(f"  fpop etas  = {ETAS_FPOP}")
    print(f"  fpop conf_delta = {DELTA_FPOP}")
    print(f"  comparator: best-fixed-path-in-hindsight on realized stream")
    print("=" * 72)

    exp3_curves = np.zeros((len(ALPHAS), SEEDS, T))
    fpop_curves = np.zeros((len(ALPHAS), len(ETAS_FPOP), SEEDS, T))

    for ai, alpha in enumerate(ALPHAS):
        t0 = time.time()
        for s in range(SEEDS):
            ec, fcs = run_seed(s, float(alpha))
            exp3_curves[ai, s] = ec
            for ei, eta_f in enumerate(ETAS_FPOP):
                fpop_curves[ai, ei, s] = fcs[eta_f]
        dt = time.time() - t0
        e_final = exp3_curves[ai, :, -1]
        line = (f"  alpha={alpha:>4.2f}  "
                f"EXP3 final={e_final.mean():7.1f}±{e_final.std():5.1f}  ")
        for ei, eta_f in enumerate(ETAS_FPOP):
            ff = fpop_curves[ai, ei, :, -1]
            line += f"FPOP(η={eta_f:g})={ff.mean():6.1f}±{ff.std():4.1f}  "
        line += f"({dt:.1f}s)"
        print(line)

    for ai, alpha in enumerate(ALPHAS):
        em = exp3_curves[ai].mean(0)
        assert em.min() >= -1e-9, \
            f"α={alpha} EXP3 mean went negative: {em.min():.3e}"
        for ei, eta_f in enumerate(ETAS_FPOP):
            fm = fpop_curves[ai, ei].mean(0)
            assert fm.min() >= -1e-9, \
                f"α={alpha}, η={eta_f} FPOP mean went negative: {fm.min():.3e}"
    print("  Sign sanity: every (α, η) mean curve has min ≥ -1e-9")

    print("\n" + "=" * 72)
    print("  Per-η final-regret summary (mean over seeds at t=T)")
    print("=" * 72)
    header = "  η".ljust(10) + "".join(f"α={a:<5g} gap   " for a in ALPHAS) + "mean|gap|"
    print(header)
    for ei, eta_f in enumerate(ETAS_FPOP):
        row = f"  {eta_f:<8g}"
        gaps = []
        for ai, alpha in enumerate(ALPHAS):
            ef = exp3_curves[ai, :, -1].mean()
            ff = fpop_curves[ai, ei, :, -1].mean()
            gap = ff - ef
            gaps.append(abs(gap))
            row += f"{gap:+7.1f}         "
        row += f"{np.mean(gaps):7.1f}"
        print(row)
    mean_abs_gap_per_eta = np.array([
        np.mean([abs(fpop_curves[ai, ei, :, -1].mean()
                     - exp3_curves[ai, :, -1].mean())
                 for ai in range(len(ALPHAS))])
        for ei in range(len(ETAS_FPOP))
    ])
    closest_ei = int(np.argmin(mean_abs_gap_per_eta))
    print(f"\n  closest-to-EXP3 η = {ETAS_FPOP[closest_ei]:g} "
          f"(mean |gap| over α = {mean_abs_gap_per_eta[closest_ei]:.1f})")
    print(f"  theory-optimal η = 1/sqrt(T) = {1.0/np.sqrt(T):.5f}")
    print("=" * 72)


    def _panel(ax, exp3, fpop, show_xlabel, show_ylabel):
        x = np.arange(1, T + 1)
        em, esd = exp3.mean(0), exp3.std(0)
        fm, fsd = fpop.mean(0), fpop.std(0)
        ax.plot(x, em, color=COL_EXP3, lw=1.4, ls="--",
                label=f"EXP3 (final={em[-1]:.0f}±{esd[-1]:.0f})")
        ax.fill_between(x, em - esd, em + esd, color=COL_EXP3, alpha=0.15)
        ax.plot(x, fm, color=COL_FPOP, lw=1.4,
                label=f"FPOP (final={fm[-1]:.0f}±{fsd[-1]:.0f})")
        ax.fill_between(x, fm - fsd, fm + fsd, color=COL_FPOP, alpha=0.15)
        ax.axhline(0, color="gray", lw=0.7, ls=":")
        if show_xlabel:
            ax.set_xlabel("Round t")
        if show_ylabel:
            ax.set_ylabel("Cumulative regret")
        ax.legend(fontsize=7, loc="upper left")
        ax.grid(alpha=0.3)


    n_rows, n_cols = len(ETAS_FPOP), len(ALPHAS)
    fig, axes = plt.subplots(n_rows, n_cols,
                             figsize=(3.6 * n_cols, 2.6 * n_rows),
                             sharey=True, sharex=True)
    for ri, eta_f in enumerate(ETAS_FPOP):
        for ci, alpha in enumerate(ALPHAS):
            ax = axes[ri, ci]
            _panel(ax, exp3_curves[ci], fpop_curves[ci, ri],
                   show_xlabel=(ri == n_rows - 1),
                   show_ylabel=(ci == 0))
            if ri == 0:
                ax.set_title(f"α = {alpha:g}", fontsize=11, fontweight="bold")
        axes[ri, 0].annotate(f"η = {eta_f:g}", xy=(-0.32, 0.5),
                             xycoords="axes fraction",
                             ha="center", va="center",
                             rotation=90, fontsize=11, fontweight="bold")

    fig.suptitle(f"Shuffled (K={K}, L={L}, P={PROB['P']}): FPOP η ablation "
                 f"under reactive adversary (per-edge EMA, η_adv={ETA_ADV}): "
                 f"regret vs α — mean ± std over {SEEDS} seeds, T={T}\n"
                 f"comparator = best fixed path in hindsight on the realized "
                 f"emitted stream  |  base = per-edge Bernoulli at "
                 f"var=1/12 (gap=0)",
                 fontweight="bold", fontsize=12)
    fig.tight_layout(rect=(0.025, 0, 1, 0.965))

    out = os.path.join(_here, "figures", "policy_regret_eta_sweep.png")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    fig.savefig(out, dpi=150, bbox_inches="tight")
    print(f"\nSaved: {out}")
