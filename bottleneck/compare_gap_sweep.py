"""
compare_gap_sweep.py — final regret vs gap (variance-matched), on the
bottleneck DAG (W=4).

Vendored port of [grid/compare_gap_sweep.py](../grid/compare_gap_sweep.py)
and [parallel/compare_gap_sweep.py](../parallel/compare_gap_sweep.py).
At weak signal (gap=0) EXP3 and FPOP give comparable regret on both
Bernoulli and Uniform streams; at one large gap the two diverge. This
sweep traces the curve in between to locate the threshold.

Variance is held fixed at v = 1/12 (the natural Uniform max with unit
support): Bernoulli on {0.5−c_B/2, 0.5+c_B/2} with c_B = 2/√12 ≈ 0.577,
Uniform on [0,1] (c_U = 1). Mean shift per edge is ±gap/2 on opt vs
non-opt; the Bernoulli bias gap/(2 c_B) must stay ≤ 0.5 → gap ≤ c_B.

A third panel adds the Tsallis-INF §8 switching adversary (200 × 1.6
schedule, OPT advantage flips sign per mode) at the same fixed variance.

EXP3 is the bottleneck edge-mode bandit ([bandit_bottleneck.py](bandit_bottleneck.py));
FPOP is [fpop_bottleneck.py](fpop_bottleneck.py). Both consume per-edge
loss streams of shape (T, E=4W) — on bottleneck the SA↔edge bijection is
1-to-1 (see [compare_policy_regret.py:36-47](compare_policy_regret.py#L36)),
so no permutation is needed.

Outputs to bottleneck/figures/gap_sweep.png.
"""
import sys, os, time, math
import numpy as np

_here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _here)

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from bandit_bottleneck import run_bandit, make_problem, default_hypers
from fpop_bottleneck   import run_fpop


# ---------------------------------------------------------------------------
T          = 5000
SEEDS      = 5
W          = 4
CONF_DELTA = 0.05

GAPS = np.array([0.0, 0.001, 0.003, 0.005, 0.01, 0.015,
                 0.02, 0.05, 0.10])

V_FIXED = 1.0 / 12.0
C_BERN  = 2.0 * np.sqrt(V_FIXED)
C_UNIF  = 2.0 * np.sqrt(3.0 * V_FIXED)

COL_EXP3 = "#c0392b"
COL_FPOP = "#1f6391"


# ---------------------------------------------------------------------------
PROB     = make_problem(W)
N_EDGES  = PROB['E']
OPT_MASK = PROB['M'][0].astype(bool)
assert OPT_MASK.sum() == 4


def shared_streams_v(seed, T, gap, c_bern, c_unif):
    """Bernoulli + Uniform loss streams at matched variance, per-edge
    mean shifted by ±gap/2 (opt = lower loss)."""
    bias = gap / (2.0 * c_bern) if c_bern > 0 else 0.0
    if abs(bias) > 0.5:
        raise ValueError(f"gap={gap}, c_bern={c_bern}: "
                         f"bias {bias:.3f} out of [-0.5, 0.5]")

    rng_s = np.random.default_rng(seed)
    p_high = np.where(OPT_MASK, 0.5 - bias, 0.5 + bias)
    bern01 = (rng_s.random((T, N_EDGES)) < p_high).astype(float)
    sto_stream = 0.5 + (bern01 - 0.5) * c_bern

    rng_a = np.random.default_rng(seed + 10_000)
    u = rng_a.random((T, N_EDGES))
    centred = 0.5 + (u - 0.5) * c_unif
    adv_stream = np.clip(centred + np.where(OPT_MASK, -gap / 2, gap / 2),
                         0.0, 1.0)
    return sto_stream, adv_stream


def switching_stream_v(seed, T, gap, c_bern):
    """Tsallis-INF §8 mode-switching Bernoulli (variance-matched).
    Schedule 200 × 1.6."""
    bias = gap / (2.0 * c_bern) if c_bern > 0 else 0.0
    if abs(bias) > 0.5:
        raise ValueError(f"gap={gap}, c_bern={c_bern}: "
                         f"bias {bias:.3f} out of [-0.5, 0.5]")

    rng = np.random.default_rng(seed + 99_991)
    out = np.zeros((T, N_EDGES), dtype=float)
    sw_dur = 200; sw_at = sw_dur; mode = 0
    for t in range(T):
        if (t + 1) > sw_at:
            mode  = 1 - mode
            sw_dur = int(math.ceil(sw_dur * 1.6))
            sw_at += sw_dur
        if mode == 0:
            p_high = np.where(OPT_MASK, 0.5 - bias, 0.5 + bias)
        else:
            p_high = np.where(OPT_MASK, 0.5 + bias, 0.5 - bias)
        bern01 = (rng.random(N_EDGES) < p_high).astype(float)
        out[t] = 0.5 + (bern01 - 0.5) * c_bern
    return out


def run_seed(seed, gap):
    sto, adv = shared_streams_v(seed, T, gap, C_BERN, C_UNIF)
    sw       = switching_stream_v(seed, T, gap, C_BERN)
    hyp      = default_hypers(W, T)

    e_b, _ = run_bandit(W=W, T=T, seed=seed, hypers=hyp, losses_stream=sto)
    e_u, _ = run_bandit(W=W, T=T, seed=seed, hypers=hyp, losses_stream=adv)
    e_s, _ = run_bandit(W=W, T=T, seed=seed, hypers=hyp, losses_stream=sw)
    f_b    = run_fpop(W=W, T=T, slip=0.0, seed=seed, eta=0.08,
                      conf_delta=CONF_DELTA, losses_stream=sto)
    f_u    = run_fpop(W=W, T=T, slip=0.0, seed=seed, eta=0.08,
                      conf_delta=CONF_DELTA, losses_stream=adv)
    f_s    = run_fpop(W=W, T=T, slip=0.0, seed=seed, eta=0.08,
                      conf_delta=CONF_DELTA, losses_stream=sw)
    return e_b[-1], e_u[-1], e_s[-1], f_b[-1], f_u[-1], f_s[-1]


# ---------------------------------------------------------------------------
if __name__ == "__main__":
    print("=" * 72)
    print(f"  Bottleneck (W={W}): gap sweep at variance "
          f"v={V_FIXED:.4f}  (c_B={C_BERN:.3f}, c_U={C_UNIF:.3f})")
    print(f"  T={T}, seeds={SEEDS}, gaps={list(GAPS)}")
    print("=" * 72)

    results = np.zeros((len(GAPS), SEEDS, 6))
    for gi, gap in enumerate(GAPS):
        t0 = time.time()
        for s in range(SEEDS):
            results[gi, s] = run_seed(s, float(gap))
        dt = time.time() - t0
        means = results[gi].mean(0)
        print(f"  gap={gap:.3f}  "
              f"EXP3 B/U/S={means[0]:7.1f}/{means[1]:7.1f}/{means[2]:7.1f}  "
              f"FPOP B/U/S={means[3]:7.1f}/{means[4]:7.1f}/{means[5]:7.1f}  "
              f"({dt:.1f}s)")

    mean = results.mean(1)
    std  = results.std(1)


    def _panel(ax, ie, jf, title):
        ax.errorbar(GAPS, mean[:, ie], yerr=std[:, ie], color=COL_EXP3,
                    lw=1.8, marker="o", capsize=3,
                    label="EXP3 (edge-mode)")
        ax.errorbar(GAPS, mean[:, jf], yerr=std[:, jf], color=COL_FPOP,
                    lw=1.8, marker="s", capsize=3,
                    label="FPOP (full-info)")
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
    fig.suptitle(f"Bottleneck (W={W}): final regret vs gap δ "
                 f"at matched variance v={V_FIXED:.3f} — "
                 f"mean ± std over {SEEDS} seeds, T={T}",
                 fontweight="bold", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.95))

    out = os.path.join(_here, "figures", "gap_sweep.png")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    fig.savefig(out, dpi=150, bbox_inches="tight")
    print(f"\nSaved: {out}")
