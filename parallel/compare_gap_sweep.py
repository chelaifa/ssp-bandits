"""
compare_gap_sweep.py — final regret vs gap (variance-matched), on the
parallel-paths DAG (K=20, L=6).

Vendored port of [grid/compare_gap_sweep.py](../grid/compare_gap_sweep.py).
At weak signal (gap=0) EXP3 and FPOP give comparable regret on both
Bernoulli and Uniform streams; at one large gap the two diverge sharply.
This sweep traces the curve in between to locate the threshold.

Variance is held fixed at v = 1/12 (the natural Uniform max with unit
support): Bernoulli on {0.5−c_B/2, 0.5+c_B/2} with c_B = 2/√12 ≈ 0.577,
Uniform on [0,1] (c_U = 1). Mean shift per edge is ±gap/2 on opt vs
non-opt; the Bernoulli bias gap/(2 c_B) must stay ≤ 0.5 → gap ≤ c_B.

A third panel adds the Tsallis-INF §8 switching adversary (200 × 1.6
schedule, OPT advantage flips sign per mode) at the same fixed variance,
to stress-test against a non-stationary environment.

EXP3 is parallel path-mode (canonical for disjoint paths, matching
[parallel/compare_parallel.py](compare_parallel.py)). FPOP is
[parallel/fpop_parallel.py](fpop_parallel.py); both consume the same
shared loss stream of shape (T, K*L) in canonical column order. FPOP
gets a permutation to its own SA ordering (reused from
[parallel/compare_parallel.py:62-83](compare_parallel.py#L62-L83)).

Outputs the figure to parallel/figures/gap_sweep.png.
"""
import sys, os, time, math
import numpy as np

_here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _here)

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from bandit_parallel import run_bandit, make_parallel
from fpop_parallel   import run_fpop, build_ssp


# ---------------------------------------------------------------------------
T          = 5000
SEEDS      = 5
K          = 20
L          = 6
CONF_DELTA = 0.05

GAPS = np.array([0.0, 0.001, 0.003, 0.005, 0.01, 0.015,
                 0.02, 0.05, 0.10])

V_FIXED = 1.0 / 12.0
C_BERN  = 2.0 * np.sqrt(V_FIXED)
C_UNIF  = 2.0 * np.sqrt(3.0 * V_FIXED)

COL_EXP3 = "#c0392b"
COL_FPOP = "#1f6391"


# ---------------------------------------------------------------------------
PROB     = make_parallel(K, L)
N_EDGES  = PROB['E']
OPT_MASK = (np.arange(N_EDGES) // L) == 0
assert OPT_MASK.sum() == L


def build_fpop_perm(K, L):
    ssp = build_ssp(K, L)
    SA = ssp['SA']
    perm = np.empty(len(SA), dtype=np.int64)
    for fpop_col, (s, a) in enumerate(SA):
        if s == "S":
            k, d = a, 0
        else:
            inner = s.split("(")[1].rstrip(")")
            kstr, dstr = inner.split(",")
            k, d = int(kstr), int(dstr)
            assert a == 0
        canonical = k * L + d
        perm[fpop_col] = canonical
    return perm


PERM = build_fpop_perm(K, L)


# ---------------------------------------------------------------------------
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
    Schedule 200 × 1.6. Mode 0: opt loss-mean = 0.5 − gap/2 (opt better).
    Mode 1: signs flipped (opt becomes worse). Rescaled to
    {0.5 − c_B/2, 0.5 + c_B/2} so variance matches the Bernoulli panel."""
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
    sw = switching_stream_v(seed, T, gap, C_BERN)

    e_b = run_bandit(K=K, L=L, T=T, delta=gap, seed=seed,
                     mode="path", loss_stream=sto)
    e_u = run_bandit(K=K, L=L, T=T, delta=gap, seed=seed,
                     mode="path", loss_stream=adv)
    e_s = run_bandit(K=K, L=L, T=T, delta=gap, seed=seed,
                     mode="path", loss_stream=sw)
    f_b = run_fpop(K=K, L=L, T=T, delta=gap, slip=0.0, seed=seed,
                   eta=0.08, conf_delta=CONF_DELTA,
                   loss_stream=sto[:, PERM])
    f_u = run_fpop(K=K, L=L, T=T, delta=gap, slip=0.0, seed=seed,
                   eta=0.08, conf_delta=CONF_DELTA,
                   loss_stream=adv[:, PERM])
    f_s = run_fpop(K=K, L=L, T=T, delta=gap, slip=0.0, seed=seed,
                   eta=0.08, conf_delta=CONF_DELTA,
                   loss_stream=sw[:, PERM])
    return e_b[-1], e_u[-1], e_s[-1], f_b[-1], f_u[-1], f_s[-1]


# ---------------------------------------------------------------------------
if __name__ == "__main__":
    print("=" * 72)
    print(f"  Parallel paths (K={K}, L={L}): gap sweep at variance "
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
                    label="EXP3 (path-mode)")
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
    fig.suptitle(f"Parallel paths (K={K}, L={L}): final regret vs gap δ "
                 f"at matched variance v={V_FIXED:.3f} — "
                 f"mean ± std over {SEEDS} seeds, T={T}",
                 fontweight="bold", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.95))

    out = os.path.join(_here, "figures", "gap_sweep.png")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    fig.savefig(out, dpi=150, bbox_inches="tight")
    print(f"\nSaved: {out}")
