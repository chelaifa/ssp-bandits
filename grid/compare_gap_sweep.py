"""
compare_gap_sweep.py — final regret vs gap (delta), variance-matched.

At weak signal (gap=0) EXP3 and FPOP give comparable regret on both
Bernoulli and Uniform streams; at one large gap the two diverge sharply.
This sweep traces the curve in between to locate the threshold where the
two algorithms start to separate.

Variance is held fixed at v = 1/12 (the natural Uniform max with unit
support): Bernoulli on {0.5−c_B/2, 0.5+c_B/2} with c_B = 2/√12 ≈ 0.577,
Uniform on [0,1] (c_U = 1). Mean shift per edge is ±gap/2 on opt vs
non-opt; Bernoulli bias gap/(2 c_B) must stay ≤ 0.5 → gap ≤ c_B ≈ 0.577.

A third panel adds the Tsallis-INF §8 switching adversary (200 × 1.6
schedule, OPT advantage flips sign per mode) to stress-test the same
algorithms against a non-stationary environment, also at fixed variance.
"""
import sys, os, time, math
import numpy as np

_here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _here)

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from bandit_grid import run as run_bandit, edge_list
from fpop_grid   import run_fpop, SA, OPT


# ---------------------------------------------------------------------------
T          = 5000
SEEDS      = 5
DELTA_FPOP = 0.05

GAPS = np.array([0.0, 0.001, 0.003, 0.005, 0.01, 0.015,
                 0.02, 0.05, 0.10])

V_FIXED = 1.0 / 12.0
C_BERN  = 2.0 * np.sqrt(V_FIXED)
C_UNIF  = 2.0 * np.sqrt(3.0 * V_FIXED)

COL_EXP3 = "#c0392b"
COL_FPOP = "#1f6391"


# ---------------------------------------------------------------------------
def edge_to_sa(edge):
    (r, c), (rp, cp) = edge
    a = 0 if cp == c + 1 else 1
    return ((r, c), a)


SA_ORDER = [edge_to_sa(e) for e in edge_list]
N_SA     = len(SA_ORDER)
assert set(SA_ORDER) == set(SA)
IS_OPT_SA = np.array([OPT.get(s) == a for (s, a) in SA_ORDER])


def shared_streams_v(seed, T, gap, c_bern, c_unif):
    bias = gap / (2.0 * c_bern) if c_bern > 0 else 0.0
    if abs(bias) > 0.5:
        raise ValueError(f"gap={gap}, c_bern={c_bern}: bias {bias:.3f} out of [-0.5, 0.5]")

    rng_s = np.random.default_rng(seed)
    p_per_edge = np.where(IS_OPT_SA, 0.5 + bias, 0.5 - bias)
    bern01 = (rng_s.random((T, N_SA)) < p_per_edge).astype(float)
    sto_stream = 0.5 + (bern01 - 0.5) * c_bern

    rng_a = np.random.default_rng(seed + 10_000)
    u = rng_a.random((T, N_SA))
    centred = 0.5 + (u - 0.5) * c_unif
    adv_stream = np.clip(centred + np.where(IS_OPT_SA, gap / 2, -gap / 2),
                         0.0, 1.0)
    return sto_stream, adv_stream


def switching_stream_v(seed, T, gap, c_bern):
    """Tsallis-INF §8 mode-switching Bernoulli (variance-matched).
    Schedule 200 × 1.6. Mode 0: opt μ = 0.5 + gap/2, non-opt 0.5 − gap/2.
    Mode 1: signs flipped (anti-opt becomes best). Rewards rescaled to
    {0.5 − c_B/2, 0.5 + c_B/2} so variance matches the Bernoulli panel."""
    bias = gap / (2.0 * c_bern) if c_bern > 0 else 0.0
    if abs(bias) > 0.5:
        raise ValueError(f"gap={gap}, c_bern={c_bern}: bias {bias:.3f} out of [-0.5, 0.5]")

    rng = np.random.default_rng(seed + 99_991)
    out = np.zeros((T, N_SA), dtype=float)
    sw_dur = 200; sw_at = sw_dur; mode = 0
    for t in range(T):
        if (t + 1) > sw_at:
            mode  = 1 - mode
            sw_dur = int(math.ceil(sw_dur * 1.6))
            sw_at += sw_dur
        if mode == 0:
            p = np.where(IS_OPT_SA, 0.5 + bias, 0.5 - bias)
        else:
            p = np.where(IS_OPT_SA, 0.5 - bias, 0.5 + bias)
        bern01 = (rng.random(N_SA) < p).astype(float)
        out[t] = 0.5 + (bern01 - 0.5) * c_bern
    return out


def run_seed(seed, gap):
    sto, adv = shared_streams_v(seed, T, gap, C_BERN, C_UNIF)
    sw = switching_stream_v(seed, T, gap, C_BERN)
    e_b = run_bandit(T=T, delta=gap, gamma=0.077, eta=0.007, beta=0.007,
                     seed=seed, reward_stream=sto)
    e_u = run_bandit(T=T, delta=gap, gamma=0.077, eta=0.007, beta=0.007,
                     seed=seed, reward_stream=adv)
    e_s = run_bandit(T=T, delta=gap, gamma=0.077, eta=0.007, beta=0.007,
                     seed=seed, reward_stream=sw)
    f_b = run_fpop(T=T, eta=0.08, delta=DELTA_FPOP, slip=0.0, gap=gap,
                   seed=seed, reward_type="adversarial",
                   reward_stream=sto, sa_order=SA_ORDER)
    f_u = run_fpop(T=T, eta=0.08, delta=DELTA_FPOP, slip=0.0, gap=gap,
                   seed=seed, reward_type="adversarial",
                   reward_stream=adv, sa_order=SA_ORDER)
    f_s = run_fpop(T=T, eta=0.08, delta=DELTA_FPOP, slip=0.0, gap=gap,
                   seed=seed, reward_type="adversarial",
                   reward_stream=sw, sa_order=SA_ORDER)
    return e_b[-1], e_u[-1], e_s[-1], f_b[-1], f_u[-1], f_s[-1]


# ---------------------------------------------------------------------------
print("=" * 72)
print(f"  Gap sweep at variance v={V_FIXED:.4f}  "
      f"(c_B={C_BERN:.3f}, c_U={C_UNIF:.3f})")
print(f"  T={T}, seeds={SEEDS}, gaps={list(GAPS)}")
print("=" * 72)

# (n_gaps, n_seeds, 6 algos: EXP3-B/U/S, FPOP-B/U/S)
results = np.zeros((len(GAPS), SEEDS, 6))
for gi, gap in enumerate(GAPS):
    t0 = time.time()
    for s in range(SEEDS):
        results[gi, s] = run_seed(s, float(gap))
    dt = time.time() - t0
    means = results[gi].mean(0)
    print(f"  gap={gap:.3f}  EXP3 B/U/S={means[0]:7.1f}/{means[1]:7.1f}/{means[2]:7.1f}  "
          f"FPOP B/U/S={means[3]:7.1f}/{means[4]:7.1f}/{means[5]:7.1f}  ({dt:.1f}s)")

mean = results.mean(1)
std  = results.std(1)


def _panel(ax, ie, jf, title):
    ax.errorbar(GAPS, mean[:, ie], yerr=std[:, ie], color=COL_EXP3,
                lw=1.8, marker="o", capsize=3,
                label=f"EXP3 (semi-bandit)")
    ax.errorbar(GAPS, mean[:, jf], yerr=std[:, jf], color=COL_FPOP,
                lw=1.8, marker="s", capsize=3,
                label=f"FPOP (full-info)")
    ax.axhline(0, color="gray", lw=0.7, ls=":")
    ax.set_xscale("symlog", linthresh=1e-3)
    ax.set_xlabel("Gap δ  (symlog, linear below 1e−3)")
    ax.set_ylabel(f"Final cumulative regret at T={T}")
    ax.set_title(title, fontsize=11, fontweight="bold")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3, which="both")


fig, axes = plt.subplots(1, 3, figsize=(20, 5.5), sharey=True)
_panel(axes[0], 0, 3, f"Bernoulli, var={V_FIXED:.3f} (c={C_BERN:.3f})")
_panel(axes[1], 1, 4, f"Uniform, var={V_FIXED:.3f} (c={C_UNIF:.3f})")
_panel(axes[2], 2, 5, f"Switching (Tsallis-INF §8), var={V_FIXED:.3f}")
fig.suptitle(f"Final regret vs gap δ at matched variance v={V_FIXED:.3f} — "
             f"mean ± std over {SEEDS} seeds, T={T}",
             fontweight="bold", fontsize=12)
fig.tight_layout(rect=(0, 0, 1, 0.95))

out = os.path.join(_here, "figures", "gap_sweep.png")
os.makedirs(os.path.dirname(out), exist_ok=True)
fig.savefig(out, dpi=150, bbox_inches="tight")
print(f"\nSaved: {out}")
