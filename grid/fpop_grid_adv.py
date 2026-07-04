"""
fpop_grid_adv.py — vendored copy of fpop_grid.py with adaptive-adversary
support. The original [fpop_grid.py](fpop_grid.py) stays byte-identical so
prior figures and scripts keep producing the same numbers; this copy is
imported by [compare_policy_regret.py](compare_policy_regret.py).

Diffs vs the original `run_fpop()`:
  - The reward_stream parameter may be either an ndarray (T x N_SA) as
    before, or a callable returning the row for round t and exposing
    `observe_path(idx)` (see [adv_adversary.py](adv_adversary.py)).
  - A precomputed `sa_to_idx` maps (s,a) tuples to indices into sa_order
    so we can feed the agent's chosen path back to the adversary as
    integer indices after each round.

The realised-loss best-fixed-path-in-hindsight comparator
(`V_star, _ = exact_dp(Rc, Pt)`) is unchanged — it guarantees regret ≥ 0
by construction, including under any adaptive adversary.
"""
import math
from collections import defaultdict
import numpy as np


# ============================================================
# Graph: 4×4 grid DAG, layered by Manhattan distance — same as fpop_grid.py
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
    if c + 1 < NG: a.append(0)
    if r + 1 < NG: a.append(1)
    return a


def inext(s, a):
    r, c = s
    return (r, c + 1) if a == 0 else (r + 1, c)


SA = [(s, a) for s in ALL for a in acts(s) if gl(s) < L]

# Maximum action-set cardinality; used as |A| in the FPOP confidence-set
# log term L_delta = log(T|S||A|/delta) per Neu et al. 2012.
NA = max(len(acts(s)) for s in ALL if acts(s))

OPT = {}
for s in ALL:
    if gl(s) >= L: continue
    OPT[s] = 0 if 0 in acts(s) else 1


def build_P(slip):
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


def exact_dp(rf, Pt):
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
# FPOP with adversary hooks
# ============================================================

def run_fpop(T=2000, eta=0.08, delta=0.05, slip=0.15,
             gap=0.3, seed=0, reward_type="adversarial",
             reward_stream=None, sa_order=None):
    rng = np.random.default_rng(seed)
    Pt  = build_P(slip)

    Nt = {sa: 0 for sa in SA}
    Mt = {sa: defaultdict(int) for sa in SA}
    Ne = {sa: 0 for sa in SA}
    Me = {sa: {} for sa in SA}
    nc = {sa: 0 for sa in SA}

    Rc = {sa: 0.0 for sa in SA}
    Y  = {sa: rng.exponential(eta) for sa in SA}
    ld = math.log(max(2.0, T * len(ALL) * NA / delta))

    mu = {sa: (1.0 if OPT.get(sa[0]) == sa[1] else 1.0 - gap)
          for sa in SA}

    regret  = np.zeros(T)
    cum_alg = 0.0

    stream_callable = callable(reward_stream)
    sa_to_idx = ({sa: i for i, sa in enumerate(sa_order)}
                 if sa_order is not None else None)

    for t in range(1, T + 1):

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

        rp = {sa: Rc[sa] + Y[sa] for sa in SA}
        pi, _ = optimistic_dp(rp, conf)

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

        if reward_stream is not None:
            row = reward_stream(t - 1) if stream_callable else reward_stream[t - 1]
            rf = {sa_order[i]: float(row[i]) for i in range(len(sa_order))}
        elif reward_type == "stochastic":
            rf = {sa: float(rng.random() < mu[sa]) for sa in SA}
        else:
            rf = {sa: float(rng.random()) for sa in SA}

        for sa in SA:
            Rc[sa] += rf[sa]

        # Adaptive adversary feedback: tell it which (s,a) the agent took.
        if stream_callable and sa_to_idx is not None:
            reward_stream.observe_path([sa_to_idx[(s, a)] for (s, a, _) in path])

        cum_alg += sum(rf[(s, a)] for (s, a, _) in path)
        V_star, _ = exact_dp(Rc, Pt)
        regret[t - 1] = V_star[SRC] - cum_alg

        for (s, a, s2) in path:
            nc[(s, a)] += 1
            Nt[(s, a)] += 1
            Mt[(s, a)][s2] += 1

        trigger = any(nc[sa] >= max(1, Ne[sa])
                      for sa in SA if nc[sa] > 0)
        if trigger:
            for sa in SA:
                Ne[sa] = Nt[sa]
                Me[sa] = dict(Mt[sa])
            nc = {sa: 0 for sa in SA}
            Y  = {sa: rng.exponential(eta) for sa in SA}

    return regret
