"""
compare_policy_regret.py — EXP3 vs FPOP under the leader-punishing EMA
adversary on the bottleneck DAG, scored by external regret on each
algorithm's realized (emitted) loss stream:

    R(t) = cum_alg(t) − min_j Σ_{s≤t} Σ_{e ∈ j} (1 − reward_emitted[s, e])

This stays ≥ 0 in expectation. Each algorithm runs its own AdaptiveAdversary
instance, so the comparator is evaluated on each algorithm's own emitted
trace. Outputs to bottleneck/figures/policy_regret_sweep.png.
"""
import sys, os, time
import numpy as np

_here = os.path.dirname(os.path.abspath(__file__))
_root = os.path.dirname(_here)
# Grid first so its policy_regret.py is the one we import; the bottleneck
# directory is added too so we can import the local _adv runners.
sys.path.insert(0, os.path.join(_root, "grid"))
sys.path.insert(0, _here)

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from bandit_bottleneck_adv import run_bandit
from fpop_bottleneck_adv   import run_fpop
from bandit_bottleneck     import make_problem
from fpop_bottleneck       import build_ssp
from adv_adversary         import AdaptiveAdversary
from policy_regret         import (RecordingAdversary,
                                   reconstruct_cum_alg_loss,
                                   realized_min_path_loss)


def build_M_sa(W):
    """(P, |SA|) path indicator on the bottleneck DAG, in the bandit edge
    order which equals the FPOP SA order by 1-to-1 bijection."""
    prob = make_problem(W)
    ssp  = build_ssp(W)
    edge_list = prob['edge_list']
    SA = ssp['SA']
    assert len(edge_list) == len(SA)
    for i, ((s, a), (u, v)) in enumerate(zip(SA, edge_list)):
        tgt = ssp['succ'](s, a)
        assert (s, tgt) == (u, v), f"W={W} bijection mismatch at {i}"
    return prob['M'].astype(float), list(SA)


# ---------------------------------------------------------------------------
T          = 10000
SEEDS      = 8
W          = 4
ETA_ADV    = 0.01
ALPHAS     = [0.0, 0.1, 0.25, 0.5, 1.0]

V_FIXED = 1.0 / 12.0
C_BERN  = 2.0 * np.sqrt(V_FIXED)

COL_EXP3 = "#c0392b"
COL_FPOP = "#1f6391"

BANDIT_HYP = dict(eta=0.015, gamma=0.10, beta=0.007)


# ---------------------------------------------------------------------------
M_SA, SA_ORDER = build_M_sa(W)
N_SA = M_SA.shape[1]
P    = M_SA.shape[0]


def base_bernoulli_stream(seed):
    """Variance-matched Bernoulli base stream at gap=0, var=1/12."""
    rng = np.random.default_rng(seed)
    bern01 = (rng.random((T, N_SA)) < 0.5).astype(float)
    return 0.5 + (bern01 - 0.5) * C_BERN


def run_seed(seed, alpha):
    base = base_bernoulli_stream(seed)
    rec_e = RecordingAdversary(AdaptiveAdversary(base, alpha=alpha,
                                                  eta_adv=ETA_ADV), T=T)
    rec_f = RecordingAdversary(AdaptiveAdversary(base, alpha=alpha,
                                                  eta_adv=ETA_ADV), T=T)
    run_bandit(W=W, T=T, seed=seed, hypers=BANDIT_HYP,
               reward_stream=rec_e)
    run_fpop(W=W, T=T, slip=0.0, seed=seed,
             reward_stream=rec_f, sa_order=SA_ORDER)

    cum_alg_e = reconstruct_cum_alg_loss(rec_e.realized, rec_e.chosen)
    cum_alg_f = reconstruct_cum_alg_loss(rec_f.realized, rec_f.chosen)
    L_min_e = realized_min_path_loss(rec_e.realized, M_SA)
    L_min_f = realized_min_path_loss(rec_f.realized, M_SA)
    return cum_alg_e - L_min_e, cum_alg_f - L_min_f


# ---------------------------------------------------------------------------
print("=" * 72)
print(f"  Bottleneck policy-regret sweep  (W={W}, T={T}, seeds={SEEDS}, "
      f"eta_adv={ETA_ADV})")
print(f"  base = Bernoulli var=1/12 (c_B={C_BERN:.3f}), gap=0")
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
    print(f"  alpha={alpha:>4.2f}  EXP3 final={e_final.mean():7.1f}±{e_final.std():5.1f}  "
          f"FPOP final={f_final.mean():7.1f}±{f_final.std():5.1f}  ({dt:.1f}s)")

for ai, alpha in enumerate(ALPHAS):
    em = exp3_curves[ai].mean(0)
    fm = fpop_curves[ai].mean(0)
    assert em.min() >= -1e-9, f"α={alpha} EXP3 mean went negative: {em.min():.3e}"
    assert fm.min() >= -1e-9, f"α={alpha} FPOP mean went negative: {fm.min():.3e}"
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


fig, axes = plt.subplots(1, len(ALPHAS), figsize=(4.2 * len(ALPHAS), 5.0),
                         sharey=True)
for ax, alpha, ec, fc in zip(axes, ALPHAS, exp3_curves, fpop_curves):
    _panel(ax, ec, fc, f"α = {alpha:g}")
axes[0].set_ylabel("Cumulative regret")
fig.suptitle(f"Bottleneck (W={W}, {P} paths, 2 MDP decisions): regret vs α — "
             f"mean ± std over {SEEDS} seeds, T={T}\n"
             f"comparator = best fixed path in hindsight on the realized "
             f"emitted stream (η_adv={ETA_ADV})  |  base = Bernoulli at "
             f"var=1/12 (gap=0)",
             fontweight="bold", fontsize=12)
fig.tight_layout(rect=(0, 0, 1, 0.92))

out = os.path.join(_here, "figures", "policy_regret_sweep.png")
os.makedirs(os.path.dirname(out), exist_ok=True)
fig.savefig(out, dpi=150, bbox_inches="tight")
print(f"\nSaved: {out}")
