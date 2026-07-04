"""
compare_policy_regret.py — EXP3 vs FPOP under the leader-punishing
per-edge EMA adversary on the shuffled-paths DAG (K=2, L=8).

Mirrors [grid/compare_policy_regret.py](../grid/compare_policy_regret.py),
[parallel/compare_policy_regret.py](../parallel/compare_policy_regret.py),
and [bottleneck/compare_policy_regret.py](../bottleneck/compare_policy_regret.py)
now that the shuffled graph uses a per-edge Bernoulli loss model (so the
per-edge EMA adversary applies the same way as on the other graphs).

Comparator = best fixed path in hindsight on each algorithm's realised
per-edge reward stream — stays ≥ 0 in expectation.

Outputs shuffled/figures/policy_regret_sweep.png.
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

V_FIXED = 1.0 / 12.0
C_BERN  = 2.0 * np.sqrt(V_FIXED)

COL_EXP3 = "#c0392b"
COL_FPOP = "#1f6391"

BANDIT_HYP = dict(eta=0.015, gamma=0.10, beta=0.007)


# ---------------------------------------------------------------------------
PROB    = make_shuffled(K, L)
N_EDGES = PROB['E']
M_SA    = PROB['M'].astype(float)
SA_ORDER = build_sa_order(K, L)
assert len(SA_ORDER) == N_EDGES, "SA/edge count mismatch"


def base_bernoulli_stream(seed):
    rng = np.random.default_rng(seed)
    bern01 = (rng.random((T, N_EDGES)) < 0.5).astype(float)
    return 0.5 + (bern01 - 0.5) * C_BERN


def run_seed(seed, alpha):
    base = base_bernoulli_stream(seed)
    rec_e = RecordingAdversary(AdaptiveAdversary(base, alpha=alpha,
                                                  eta_adv=ETA_ADV), T=T)
    rec_f = RecordingAdversary(AdaptiveAdversary(base, alpha=alpha,
                                                  eta_adv=ETA_ADV), T=T)
    run_bandit(K=K, L=L, T=T, seed=seed, hypers=BANDIT_HYP,
               reward_stream=rec_e)
    run_fpop(K=K, L=L, T=T, slip=0.0, seed=seed,
             reward_stream=rec_f, sa_order=SA_ORDER)

    cum_e = reconstruct_cum_alg_loss(rec_e.realized, rec_e.chosen)
    L_e   = realized_min_path_loss(rec_e.realized, M_SA)
    cum_f = reconstruct_cum_alg_loss(rec_f.realized, rec_f.chosen)
    L_f   = realized_min_path_loss(rec_f.realized, M_SA)
    return cum_e - L_e, cum_f - L_f


# ---------------------------------------------------------------------------
if __name__ == "__main__":
    print("=" * 72)
    print(f"  Shuffled policy-regret sweep  (K={K}, L={L}, P={PROB['P']}, "
          f"E={N_EDGES}, T={T}, seeds={SEEDS}, eta_adv={ETA_ADV})")
    print(f"  base = per-edge Bernoulli var=1/12 (c_B={C_BERN:.3f}), gap=0")
    print(f"  alphas = {ALPHAS}")
    print("=" * 72)

    exp3_curves = np.zeros((len(ALPHAS), SEEDS, T))
    fpop_curves = np.zeros((len(ALPHAS), SEEDS, T))

    for ai, alpha in enumerate(ALPHAS):
        t0 = time.time()
        for s in range(SEEDS):
            r_e, r_f = run_seed(s, float(alpha))
            exp3_curves[ai, s] = r_e
            fpop_curves[ai, s] = r_f
        dt = time.time() - t0
        e_final = exp3_curves[ai, :, -1]
        f_final = fpop_curves[ai, :, -1]
        print(f"  alpha={alpha:>4.2f}  "
              f"EXP3 final={e_final.mean():7.1f}±{e_final.std():5.1f}  "
              f"FPOP final={f_final.mean():7.1f}±{f_final.std():5.1f}  "
              f"({dt:.1f}s)")

    for ai, alpha in enumerate(ALPHAS):
        em = exp3_curves[ai].mean(0)
        fm = fpop_curves[ai].mean(0)
        assert em.min() >= -1e-9, f"α={alpha} EXP3 mean negative: {em.min():.3e}"
        assert fm.min() >= -1e-9, f"α={alpha} FPOP mean negative: {fm.min():.3e}"
    print("  Sign sanity: regret ≥ 0 confirmed for every α.")


    def _panel(ax, exp3, fpop, title):
        x = np.arange(1, T + 1)
        em, esd = exp3.mean(0), exp3.std(0)
        fm, fsd = fpop.mean(0), fpop.std(0)
        ax.plot(x, em, color=COL_EXP3, lw=1.6,
                label=f"EXP3 (final={em[-1]:.0f}±{esd[-1]:.0f})")
        ax.fill_between(x, em - esd, em + esd, color=COL_EXP3, alpha=0.15)
        ax.plot(x, fm, color=COL_FPOP, lw=1.6,
                label=f"FPOP (final={fm[-1]:.0f}±{fsd[-1]:.0f})")
        ax.fill_between(x, fm - fsd, fm + fsd, color=COL_FPOP, alpha=0.15)
        ax.axhline(0, color="gray", lw=0.7, ls=":")
        ax.set_xlabel("Round t")
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.legend(fontsize=9, loc="upper left")
        ax.grid(alpha=0.3)


    fig, axes = plt.subplots(1, len(ALPHAS),
                             figsize=(4.2 * len(ALPHAS), 5.0),
                             sharey=True)
    for ax, alpha, ec, fc in zip(axes, ALPHAS, exp3_curves, fpop_curves):
        _panel(ax, ec, fc, f"α = {alpha:g}")
    axes[0].set_ylabel("Cumulative regret")
    fig.suptitle(f"Shuffled (K={K}, L={L}, P={PROB['P']}, per-edge losses): "
                 f"regret vs α — mean ± std over {SEEDS} seeds, T={T}\n"
                 f"comparator = best fixed path in hindsight on the realised "
                 f"emitted per-edge stream (η_adv={ETA_ADV})  |  base = "
                 f"per-edge Bernoulli at var=1/12 (gap=0)",
                 fontweight="bold", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.92))

    out = os.path.join(_here, "figures", "policy_regret_sweep.png")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    fig.savefig(out, dpi=150, bbox_inches="tight")
    print(f"\nSaved: {out}")
