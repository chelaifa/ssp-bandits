"""
FPOP — Follow the Perturbed Optimistic Policy
Neu, György, Szepesvári (AISTATS 2012)

"The adversarial stochastic shortest path problem with unknown
 transition probabilities"

Reward types:
  "stochastic"  — fixed Bernoulli means → regret = O(1)
  "adversarial"  — r_t(s,a) ~ Uniform[0,1] each episode → regret = Õ(√T)
"""

import math, time
import numpy as np
import matplotlib.pyplot as plt
from collections import defaultdict
from matplotlib.colors import Normalize
from matplotlib.cm import ScalarMappable
from matplotlib.lines import Line2D

# ============================================================
# 1.  Loop-free SSP on a 4×4 grid DAG
#     Layers = Manhattan distance from source
# ============================================================
NG = 4
L  = 2 * (NG - 1)  # 6 transition layers

layers = {}
for _l in range(L + 1):
    layers[_l] = [(r, c) for r in range(NG) for c in range(NG)
                  if r + c == _l]

ALL = [(r, c) for r in range(NG) for c in range(NG)]
SRC, SNK = (0, 0), (NG - 1, NG - 1)


def gl(s):
    return s[0] + s[1]


def acts(s):
    r, c = s
    a = []
    if c + 1 < NG: a.append(0)   # R (right)
    if r + 1 < NG: a.append(1)   # D (down)
    return a


def inext(s, a):
    r, c = s
    return (r, c + 1) if a == 0 else (r + 1, c)


# All non-terminal state-action pairs
SA = [(s, a) for s in ALL for a in acts(s) if gl(s) < L]

# Maximum action-set cardinality; used as |A| in the FPOP confidence-set
# log term L_delta = log(T|S||A|/delta) per Neu et al. 2012.
NA = max(len(acts(s)) for s in ALL if acts(s))

# Optimal policy: go right when possible, then down
OPT = {}
for s in ALL:
    if gl(s) >= L: continue
    OPT[s] = 0 if 0 in acts(s) else 1

# Deterministic OPT trajectory under no-slip dynamics — the (s, a) sequence
# the optimal policy would visit. Used as a same-realisation pseudo-regret
# comparator in the switching adversarial mode (mirrors bandit_grid's approach).
OPT_PATH = []
_s = SRC
while gl(_s) < L:
    _a = OPT[_s]
    OPT_PATH.append((_s, _a))
    _s = inext(_s, _a)


# All loop-free SRC→SNK paths as length-L (s,a) sequences. Used to compute the
# best-fixed-path-in-hindsight comparator when run_fpop is given a reward_stream
# — matches bandit_grid's comparator so the two algorithms are directly
# comparable in magnitude (and regret stays ≥ 0).
def _enumerate_paths(s, prefix):
    if gl(s) >= L:
        return [list(prefix)]
    out = []
    for a in acts(s):
        prefix.append((s, a))
        out += _enumerate_paths(inext(s, a), prefix)
        prefix.pop()
    return out

PATHS_SA = _enumerate_paths(SRC, [])  # list of length-L (s,a) sequences


def _build_paths_matrix(sa_order):
    """Return shape (P, |sa_order|) {0,1} path-incidence matrix."""
    pos = {sa: i for i, sa in enumerate(sa_order)}
    Mp = np.zeros((len(PATHS_SA), len(sa_order)), dtype=np.float64)
    for k, p in enumerate(PATHS_SA):
        for sa in p:
            Mp[k, pos[sa]] = 1.0
    return Mp


def build_P(slip):
    """Build the TRUE transition function (unknown to the agent)."""
    P = {}
    for s in ALL:
        l = gl(s)
        if l >= L: continue
        for a in acts(s):
            tgt = inext(s, a)
            nxt = layers[l + 1]
            others = [x for x in nxt if x != tgt]
            P[(s, a)] = {}
            if not others or slip < 1e-12:
                P[(s, a)][tgt] = 1.0
            else:
                P[(s, a)][tgt] = 1.0 - slip
                for o in others:
                    P[(s, a)][o] = slip / len(others)
    return P


# ============================================================
# 2.  DP routines
# ============================================================

def exact_dp(rf, Pt):
    """Optimal value & policy under known P (for comparator)."""
    V = {s: 0.0 for s in layers[L]}
    pi = {}
    for l in range(L - 1, -1, -1):
        for s in layers[l]:
            bv, ba = -1e18, None
            for a in acts(s):
                q = rf.get((s, a), 0.0)
                for s2 in layers[l + 1]:
                    q += Pt[(s, a)].get(s2, 0.0) * V[s2]
                if q > bv:
                    bv, ba = q, a
            V[s] = bv
            pi[s] = ba
    return V, pi


def opt_shift(Pb, rad, nxt, V):
    """Optimistic transition: shift mass toward best next state
    within L1-ball of radius rad around Pb."""
    if len(nxt) <= 1 or rad < 1e-12:
        return dict(Pb)
    ss = sorted(nxt, key=lambda s: V.get(s, 0.0))
    best = ss[-1]
    Po = {s: Pb.get(s, 0.0) for s in nxt}
    bud = rad / 2.0
    for s in ss[:-1]:
        if bud < 1e-15: break
        t = min(Po[s], bud)
        Po[s] -= t
        Po[best] += t
        bud -= t
    return Po


def optimistic_dp(rf, conf):
    """Algorithm 2: extended DP — backward induction with
    joint optimisation over policy and transitions."""
    V = {s: 0.0 for s in layers[L]}
    pi = {}
    for l in range(L - 1, -1, -1):
        for s in layers[l]:
            bv, ba = -1e18, None
            for a in acts(s):
                r = rf.get((s, a), 0.0)
                Pb, rad, nxt = conf[(s, a)]
                Po = opt_shift(Pb, rad, nxt, V)
                q = r + sum(Po[s2] * V[s2] for s2 in nxt)
                if q > bv:
                    bv, ba = q, a
            V[s] = bv
            pi[s] = ba
    return pi, V


# ============================================================
# 3.  FPOP  (Algorithm 1)
# ============================================================

def run_fpop(T=2000, eta=0.08, delta=0.05, slip=0.15,
             gap=0.3, seed=0, reward_type="adversarial",
             reward_stream=None, sa_order=None, switching=False,
             mu_stream=None):
    """
    Parameters
    ----------
    T            : number of episodes
    eta          : FPL perturbation scale
    delta        : confidence parameter for L1-balls
    slip         : true transition noise (unknown to agent)
    gap          : reward gap optimal vs suboptimal (stochastic mode,
                   also reused for switching adversarial reward magnitude)
    seed         : RNG seed
    reward_type  : "stochastic" or "adversarial"
    switching    : if True, override the adversarial reward branch with
                   the Tsallis-INF §8 mode-switching Bernoulli rewards
                   (same opt action remains optimal in both modes).
    """
    rng = np.random.default_rng(seed)
    Pt  = build_P(slip)

    # --- bookkeeping (agent's data) ---
    Nt = {sa: 0 for sa in SA}                       # total visits
    Mt = {sa: defaultdict(int) for sa in SA}         # total transitions
    Ne = {sa: 0 for sa in SA}                        # visits at epoch start
    Me = {sa: {} for sa in SA}                       # transitions at epoch start
    nc = {sa: 0 for sa in SA}                        # within-epoch visits

    Rc = {sa: 0.0 for sa in SA}                      # cumulative reward R_{t-1}
    Y  = {sa: rng.exponential(eta) for sa in SA}     # FPL perturbation
    ld = math.log(max(2.0, T * len(ALL) * NA / delta))

    # stochastic means (only used if reward_type == "stochastic")
    mu = {sa: (1.0 if OPT.get(sa[0]) == sa[1] else 1.0 - gap)
          for sa in SA}

    regret  = np.zeros(T)
    cum_alg = 0.0
    cum_opt_path = 0.0   # used only in switching mode

    # Switching adversarial schedule (mirrors bandit_grid.run): duration
    # starts at 200 and grows by ×1.6 after each flip.
    sw_dur = 200; sw_at = sw_dur; sw_mode = 0

    # Best-fixed-path-in-hindsight bookkeeping (used only with reward_stream).
    if reward_stream is not None:
        _stream_order = sa_order if sa_order is not None else SA
        _M_paths      = _build_paths_matrix(_stream_order)
        _Rc_vec       = np.zeros(len(_stream_order))

    # μ-stream comparator: per-round regret = OPT_PATH·μ - algo_path·μ.
    # Always ≥ 0 since OPT (s,a) have the maximum μ in every round, regardless
    # of slip-induced state variation. Use this when slip > 0 or when direct
    # comparability with the bandit μ-stream regret is needed.
    use_mu = mu_stream is not None
    if use_mu:
        _mu_order = sa_order if sa_order is not None else SA
        _mu_idx   = {sa: i for i, sa in enumerate(_mu_order)}
        _opt_path_idxs = [_mu_idx[sa] for sa in OPT_PATH]
        cum_alg_mu = 0.0
        cum_opt_mu = 0.0

    for t in range(1, T + 1):

        if switching and t > sw_at:
            sw_mode = 1 - sw_mode
            sw_dur  = int(math.ceil(sw_dur * 1.6))
            sw_at  += sw_dur

        # ── Step 1: build confidence sets (Eq 3 only — no Eq 4 intersection) ──
        conf = {}
        for (s, a) in SA:
            l   = gl(s)
            nxt = layers[l + 1]
            n   = Ne[(s, a)]
            if n == 0:
                Pb = {x: 1.0 / len(nxt) for x in nxt}
            else:
                Pb = {x: Me[(s, a)].get(x, 0) / n for x in nxt}
            rad = min(math.sqrt(2.0 * len(nxt) * ld / max(1, n)), 2.0)
            conf[(s, a)] = (Pb, rad, nxt)

        # ── Step 1 cont: optimistic planning (Eq 1) ──
        rp = {sa: Rc[sa] + Y[sa] for sa in SA}
        pi, _ = optimistic_dp(rp, conf)

        # ── Step 2: traverse path following pi_t ──
        x = SRC
        path = []
        for _l in range(L):
            a  = pi[x]
            tr = Pt[(x, a)]
            ns = list(tr.keys())
            ps = [tr[s2] for s2 in ns]
            x2 = ns[rng.choice(len(ns), p=ps)]
            path.append((x, a, x2))
            x = x2

        # ── Step 3: observe reward r_t (full information) ──
        mu_t = None  # only populated in switching mode (used in regret block)
        if reward_stream is not None:
            row = reward_stream[t - 1]
            rf = {sa_order[i]: float(row[i]) for i in range(len(sa_order))}
        elif reward_type == "stochastic":
            rf = {sa: float(rng.random() < mu[sa]) for sa in SA}
        elif switching:
            # Tsallis-INF §8 structure (rewards). Same opt action in both modes:
            #   mode 0: opt ~ Bern(1),     non-opt ~ Bern(1 - gap)
            #   mode 1: opt ~ Bern(gap),   non-opt ~ Bern(0)
            if sw_mode == 0:
                mu_t = {sa: 1.0 if OPT.get(sa[0]) == sa[1] else 1.0 - gap
                        for sa in SA}
            else:
                mu_t = {sa: gap if OPT.get(sa[0]) == sa[1] else 0.0
                        for sa in SA}
            rf = {sa: float(rng.random() < mu_t[sa]) for sa in SA}
        else:
            rf = {sa: float(rng.random()) for sa in SA}

        for sa in SA:
            Rc[sa] += rf[sa]

        # ── regret computation ──
        cum_alg += sum(rf[(s, a)] for (s, a, _) in path)
        if use_mu:
            mu_t = mu_stream[t - 1]
            cum_alg_mu += sum(mu_t[_mu_idx[(s, a)]] for (s, a, _) in path)
            cum_opt_mu += float(mu_t[_opt_path_idxs].sum())
            regret[t - 1] = cum_opt_mu - cum_alg_mu
        elif switching:
            # Pseudo-regret using *expected* per-step rewards mu_t (not the
            # noisy realisations rf). In Tsallis-INF §8, every OPT (s,a) shares
            # the same mu_t value, so a path of OPT actions has expected return
            # equal to the OPT_PATH baseline regardless of slip-induced state
            # variation. Non-OPT actions have strictly lower mu_t. Hence the
            # per-round regret is ≥ 0 deterministically (no Bernoulli noise).
            mu_alg = sum(mu_t[(s, a)] for (s, a, _) in path)
            mu_opt = sum(mu_t[(s, a)] for (s, a) in OPT_PATH)
            cum_opt_path += mu_opt - mu_alg
            regret[t - 1] = cum_opt_path
        elif reward_stream is not None:
            # Best-fixed-path-in-hindsight on the realised stream — matches
            # bandit_grid.run's comparator so EXP3 and FPOP regret magnitudes
            # are directly comparable. Regret stays ≥ 0 since per round the
            # best path's reward dominates the algorithm's actual path reward.
            _Rc_vec += reward_stream[t - 1]
            regret[t - 1] = float((_M_paths @ _Rc_vec).max()) - cum_alg
        else:
            V_star, _ = exact_dp(Rc, Pt)
            regret[t - 1] = V_star[SRC] - cum_alg

        # ── Step 4: update transition counts ──
        for (s, a, s2) in path:
            nc[(s, a)] += 1
            Nt[(s, a)] += 1
            Mt[(s, a)][s2] += 1

        # ── Step 5: epoch management (doubling trick) ──
        trigger = any(nc[sa] >= max(1, Ne[sa])
                      for sa in SA if nc[sa] > 0)
        if trigger:
            for sa in SA:
                Ne[sa] = Nt[sa]
                Me[sa] = dict(Mt[sa])
            nc = {sa: 0 for sa in SA}
            Y  = {sa: rng.exponential(eta) for sa in SA}

    return regret


def run_with_history(T=2000, eta=0.08, delta=0.05, slip=0.0,
                     gap=0.3, seed=0, reward_type="adversarial",
                     reward_stream=None, sa_order=None, checkpoints=None):
    """Run FPOP and return (regret, path_history, sa_visits, snapshots).

    - path_history: (T,) list of path-edge-tuples (length L) for each round.
    - sa_visits: (|SA|,) cumulative (s,a) visit counts at T, ordered by
      `sa_order` if provided, else by module-level SA order.
    - snapshots: {t: sa_visits_at_t (shape |SA|)} at each checkpoint round,
      ordered consistently with `sa_order` (or SA).
    """
    rng = np.random.default_rng(seed)
    Pt = build_P(slip)

    Nt = {sa: 0 for sa in SA}
    Mt = {sa: defaultdict(int) for sa in SA}
    Ne = {sa: 0 for sa in SA}
    Me = {sa: {} for sa in SA}
    nc = {sa: 0 for sa in SA}
    Rc = {sa: 0.0 for sa in SA}
    Y = {sa: rng.exponential(eta) for sa in SA}
    ld = math.log(max(2.0, T * len(ALL) * NA / delta))
    mu = {sa: (1.0 if OPT.get(sa[0]) == sa[1] else 1.0 - gap) for sa in SA}

    regret = np.zeros(T)
    cum_alg = 0.0
    path_history = [None] * T

    cp_set = set(int(c) for c in checkpoints) if checkpoints else set()
    snapshots = {}
    order = sa_order if sa_order is not None else SA

    for t in range(1, T + 1):
        conf = {}
        for (s, a) in SA:
            l = gl(s); nxt = layers[l + 1]; n = Ne[(s, a)]
            Pb = ({x: 1.0 / len(nxt) for x in nxt} if n == 0
                  else {x: Me[(s, a)].get(x, 0) / n for x in nxt})
            rad = min(math.sqrt(2.0 * len(nxt) * ld / max(1, n)), 2.0)
            conf[(s, a)] = (Pb, rad, nxt)

        rp = {sa: Rc[sa] + Y[sa] for sa in SA}
        pi, _ = optimistic_dp(rp, conf)

        x = SRC; path = []
        for _l in range(L):
            a = pi[x]; tr = Pt[(x, a)]
            ns = list(tr.keys()); ps = [tr[s2] for s2 in ns]
            x2 = ns[rng.choice(len(ns), p=ps)]
            path.append((x, a, x2)); x = x2

        if reward_stream is not None:
            row = reward_stream[t - 1]
            rf = {sa_order[i]: float(row[i]) for i in range(len(sa_order))}
        elif reward_type == "stochastic":
            rf = {sa: float(rng.random() < mu[sa]) for sa in SA}
        else:
            rf = {sa: float(rng.random()) for sa in SA}

        for sa in SA:
            Rc[sa] += rf[sa]

        cum_alg += sum(rf[(s, a)] for (s, a, _) in path)
        V_star, _ = exact_dp(Rc, Pt)
        regret[t - 1] = V_star[SRC] - cum_alg

        path_history[t - 1] = tuple((s, s2) for (s, _, s2) in path)

        for (s, a, s2) in path:
            nc[(s, a)] += 1; Nt[(s, a)] += 1; Mt[(s, a)][s2] += 1

        if any(nc[sa] >= max(1, Ne[sa]) for sa in SA if nc[sa] > 0):
            for sa in SA:
                Ne[sa] = Nt[sa]; Me[sa] = dict(Mt[sa])
            nc = {sa: 0 for sa in SA}
            Y = {sa: rng.exponential(eta) for sa in SA}

        if t in cp_set:
            snapshots[t] = np.array([Nt[sa] for sa in order], dtype=np.int64)

    sa_visits = np.array([Nt[sa] for sa in order], dtype=np.int64)
    return regret, path_history, sa_visits, snapshots


def run_with_snapshots(T=2000, eta=0.08, delta=0.05, slip=0.15,
                        gap=0.3, seed=0, reward_type="adversarial",
                        checkpoints=None):
    """Return snapshots {t: dict(edge_list, edge_vals, learned_edges,
    true_opt_edges, n=4)} of FPOP state at each checkpoint step."""
    if checkpoints is None:
        checkpoints = [max(1, T // 4), max(1, T // 2), max(1, 3 * T // 4), T]
    checkpoints = sorted(set(int(c) for c in checkpoints))
    cp_set = set(checkpoints)

    rng = np.random.default_rng(seed)
    Pt = build_P(slip)

    Nt = {sa: 0 for sa in SA}
    Mt = {sa: defaultdict(int) for sa in SA}
    Ne = {sa: 0 for sa in SA}
    Me = {sa: {} for sa in SA}
    nc = {sa: 0 for sa in SA}
    Rc = {sa: 0.0 for sa in SA}
    Y = {sa: rng.exponential(eta) for sa in SA}
    ld = math.log(max(2.0, T * len(ALL) * NA / delta))
    mu = {sa: (1.0 if OPT.get(sa[0]) == sa[1] else 1.0 - gap) for sa in SA}

    # Edge list in same format as bandit_grid (u, v) tuples of (r, c).
    edge_list = [(s, inext(s, a)) for (s, a) in SA]
    # True optimum is a single path: follow OPT from SRC to SNK.
    true_opt_edges = []
    _x = SRC
    while _x in OPT:
        _a = OPT[_x]
        _nxt = inext(_x, _a)
        true_opt_edges.append((_x, _nxt))
        _x = _nxt

    snapshots = {}

    for t in range(1, T + 1):
        conf = {}
        for (s, a) in SA:
            l = gl(s); nxt = layers[l + 1]; n = Ne[(s, a)]
            Pb = ({x: 1.0 / len(nxt) for x in nxt} if n == 0
                  else {x: Me[(s, a)].get(x, 0) / n for x in nxt})
            rad = min(math.sqrt(2.0 * len(nxt) * ld / max(1, n)), 2.0)
            conf[(s, a)] = (Pb, rad, nxt)

        rp = {sa: Rc[sa] + Y[sa] for sa in SA}
        pi, _ = optimistic_dp(rp, conf)

        x = SRC; path = []
        for _l in range(L):
            a = pi[x]; tr = Pt[(x, a)]
            ns = list(tr.keys()); ps = [tr[s2] for s2 in ns]
            x2 = ns[rng.choice(len(ns), p=ps)]
            path.append((x, a, x2)); x = x2

        if reward_type == "stochastic":
            rf = {sa: float(rng.random() < mu[sa]) for sa in SA}
        else:
            rf = {sa: float(rng.random()) for sa in SA}
        for sa in SA:
            Rc[sa] += rf[sa]

        for (s, a, s2) in path:
            nc[(s, a)] += 1; Nt[(s, a)] += 1; Mt[(s, a)][s2] += 1
        if any(nc[sa] >= max(1, Ne[sa]) for sa in SA if nc[sa] > 0):
            for sa in SA:
                Ne[sa] = Nt[sa]; Me[sa] = dict(Mt[sa])
            nc = {sa: 0 for sa in SA}
            Y = {sa: rng.exponential(eta) for sa in SA}

        if t in cp_set:
            # Edge-value = normalised visit count
            visits = np.array([Nt[sa] for sa in SA], dtype=float)
            vmax = max(visits.max(), 1.0)
            edge_vals = visits / vmax
            # Learned path: follow pi from SRC
            learned_edges = []
            xl = SRC
            for _ in range(L):
                al = pi.get(xl)
                if al is None: break
                nxt = inext(xl, al)
                learned_edges.append((xl, nxt))
                xl = nxt
            snapshots[t] = dict(edge_list=list(edge_list),
                                 edge_vals=edge_vals,
                                 learned_edges=learned_edges,
                                 true_opt_edges=list(true_opt_edges),
                                 n=NG)

    return snapshots, checkpoints


def run_fpop_info(T=2000, **kw):
    """Run FPOP, return final policy + visit counts."""
    rng   = np.random.default_rng(kw.get('seed', 0))
    Pt    = build_P(kw.get('slip', 0.15))
    eta   = kw.get('eta', 0.08)
    delta = kw.get('delta', 0.05)

    Nt = {sa: 0 for sa in SA}
    Mt = {sa: defaultdict(int) for sa in SA}
    Ne = {sa: 0 for sa in SA}
    Me = {sa: {} for sa in SA}
    nc = {sa: 0 for sa in SA}
    Rc = {sa: 0.0 for sa in SA}
    Y  = {sa: rng.exponential(eta) for sa in SA}
    ld = math.log(max(2.0, T * len(ALL) * NA / delta))

    last_pi = {}
    for t in range(1, T + 1):
        conf = {}
        for (s, a) in SA:
            l = gl(s); nxt = layers[l + 1]; n = Ne[(s, a)]
            Pb = ({x: 1.0 / len(nxt) for x in nxt} if n == 0
                  else {x: Me[(s, a)].get(x, 0) / n for x in nxt})
            rad = min(math.sqrt(2.0 * len(nxt) * ld / max(1, n)), 2.0)
            conf[(s, a)] = (Pb, rad, nxt)

        rp = {sa: Rc[sa] + Y[sa] for sa in SA}
        pi, _ = optimistic_dp(rp, conf)
        last_pi = dict(pi)

        x = SRC; path = []
        for _l in range(L):
            a = pi[x]; tr = Pt[(x, a)]
            ns = list(tr.keys()); ps = [tr[s2] for s2 in ns]
            x2 = ns[rng.choice(len(ns), p=ps)]
            path.append((x, a, x2)); x = x2

        rf = {sa: float(rng.random()) for sa in SA}
        for sa in SA:
            Rc[sa] += rf[sa]

        for (s, a, s2) in path:
            nc[(s, a)] += 1
            Nt[(s, a)] += 1
            Mt[(s, a)][s2] += 1

        if any(nc[sa] >= max(1, Ne[sa]) for sa in SA if nc[sa] > 0):
            for sa in SA:
                Ne[sa] = Nt[sa]
                Me[sa] = dict(Mt[sa])
            nc = {sa: 0 for sa in SA}
            Y  = {sa: rng.exponential(eta) for sa in SA}

    return last_pi, Nt


# ============================================================
# 4.  Plotting helpers
# ============================================================

C4 = ["#e74c3c", "#3498db", "#2ecc71", "#9b59b6"]


def avg_regret(seeds=10, **kw):
    a = np.array([run_fpop(seed=i, **kw) for i in range(seeds)])
    return a.mean(0), a.std(0)


def make_regret_fig(vals, labels, pk, title, base, seeds=10):
    T = base['T']
    x = np.arange(1, T + 1)
    fig, ax = plt.subplots(figsize=(9, 5))
    fig.suptitle(title, fontweight="bold", fontsize=12)
    for v, lb, col in zip(vals, labels, C4):
        m, sd = avg_regret(seeds=seeds, **{**base, pk: v})
        ax.plot(x, m, color=col, label=lb, lw=1.8)
        ax.fill_between(x, m - sd, m + sd, alpha=0.12, color=col)
    ax.axhline(0, color="gray", lw=0.7, ls=":")
    ax.set_xlabel("Episode t")
    ax.set_ylabel("Cumulative regret")
    ax.legend(fontsize=9)
    fig.tight_layout()
    return fig


def draw_policy(ax, pi, Nt, title):
    vis = {}
    for s in ALL:
        if gl(s) >= L:
            vis[s] = 0; continue
        vis[s] = sum(Nt.get((s, a), 0) for a in acts(s))
    mv = max(max(vis.values()), 1)
    cmap = plt.cm.YlOrRd
    norm = Normalize(vmin=0, vmax=mv)

    # background edges
    for s in ALL:
        for a in acts(s):
            r2, c2 = inext(s, a)
            r, c = s
            ax.plot([c, c2], [r, r2], color="#ddd", lw=1, zorder=1)

    for s in ALL:
        if gl(s) >= L: continue
        r, c = s
        # ghost: optimal policy
        oa = OPT[s]
        or2, oc2 = inext(s, oa)
        ax.annotate("",
                     xy=(oc2 * 0.35 + c * 0.65, or2 * 0.35 + r * 0.65),
                     xytext=(c, r),
                     arrowprops=dict(arrowstyle='->', color='#3498db',
                                     lw=3.5, alpha=0.25, mutation_scale=22),
                     zorder=2)
        # learned policy
        a = pi.get(s)
        if a is not None:
            r2, c2 = inext(s, a)
            ax.annotate("",
                         xy=(c2 * 0.35 + c * 0.65, r2 * 0.35 + r * 0.65),
                         xytext=(c, r),
                         arrowprops=dict(arrowstyle='->',
                                         color=cmap(norm(vis[s])),
                                         lw=2.5, mutation_scale=18),
                         zorder=5)

    for s in ALL:
        r, c = s
        col = "#2ecc71" if s == SRC else \
              "#e74c3c" if s == SNK else "steelblue"
        ax.plot(c, r, "o", color=col, ms=12, zorder=6)

    ax.legend(handles=[
        Line2D([0], [0], color='#3498db', lw=3, alpha=0.4, label='Optimal'),
        Line2D([0], [0], color='#e74c3c', lw=2.5, label='Learned'),
    ], fontsize=7, loc="lower right")

    sm = ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    plt.colorbar(sm, ax=ax, label="Visits", shrink=0.75)
    ax.set_xlim(-0.5, 3.5)
    ax.set_ylim(-0.5, 3.5)
    ax.invert_yaxis()
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title(title, fontsize=9)


def make_grid_fig(vals, labels, pk, title, base, Tg=2000):
    n = len(vals)
    fig, axes = plt.subplots(1, n, figsize=(6 * n, 6))
    if n == 1: axes = [axes]
    fig.suptitle(title, fontweight="bold", fontsize=11)
    for v, lb, ax in zip(vals, labels, axes):
        pi, Nt = run_fpop_info(**{**base, pk: v, 'T': Tg, 'seed': 0})
        draw_policy(ax, pi, Nt, lb)
    fig.tight_layout()
    return fig


