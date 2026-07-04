"""
FPOP (follow the perturbed optimistic policy) on the SHUFFLED-PATHS DAG
with FULL-INFORMATION feedback. Mirrors fpop_grid.py / fpop_bottleneck.py.

Loss model — per-edge Bernoulli (matches the bandit runner):
    Path 0 is optimal; all L edges on it have mean 0.
    All other edges have mean delta.

The SA ↔ edge correspondence is 1-to-1 (each (s,a) maps to a unique
directed edge (s, succ(s,a))). Loss streams of shape (T, |SA|) feed
straight in without permutation when `sa_order` matches the bandit's
`make_shuffled` edge ordering — see `build_sa_order()` below.
"""
import math
import numpy as np
from collections import defaultdict


def build_ssp(K, L):
    """Loop-free SSP for the layered fully-connected DAG."""
    S, T = "S", "T"
    layers = {0: [S]}
    for d in range(1, L):
        layers[d] = [(d, i) for i in range(K)]
    layers[L] = [T]

    all_states = [s for l in sorted(layers) for s in layers[l]]
    state_layer = {}
    for l, sts in layers.items():
        for s in sts:
            state_layer[s] = l

    def acts(s):
        l = state_layer[s]
        if l >= L:
            return []
        if l < L - 1:
            return list(range(K))
        return [0]

    def succ(s, a):
        l = state_layer[s]
        if l < L - 1:
            return layers[l + 1][a]
        return T

    SA = []
    for s in all_states:
        for a in acts(s):
            SA.append((s, a))
    sa_idx = {sa: i for i, sa in enumerate(SA)}

    opt_sa = set()
    cur = S
    for d in range(L):
        opt_sa.add((cur, 0))
        cur = succ(cur, 0)

    opt_mask = np.zeros(len(SA))
    for sa in opt_sa:
        opt_mask[sa_idx[sa]] = 1.0

    n_free = L - 1
    n_paths = K ** n_free

    nA = max((len(acts(s)) for s in all_states if acts(s)), default=1)

    return dict(S=S, T=T, layers=layers, L=L, K=K,
                all_states=all_states, state_layer=state_layer,
                acts=acts, succ=succ, SA=SA, sa_idx=sa_idx,
                opt_sa=opt_sa, opt_mask=opt_mask,
                n_free=n_free, n_paths=n_paths, nA=nA)


def build_P(ssp, slip=0.0):
    """Transition model; slip=0 → deterministic."""
    Pt = {}
    for (s, a) in ssp['SA']:
        tgt = ssp['succ'](s, a)
        l_next = ssp['state_layer'][tgt]
        nxt = list(ssp['layers'][l_next])
        others = [x for x in nxt if x != tgt]
        if not others or slip < 1e-12:
            Pt[(s, a)] = {tgt: 1.0}
        else:
            Pt[(s, a)] = {tgt: 1.0 - slip}
            for o in others:
                Pt[(s, a)][o] = slip / len(others)
    return Pt


def build_sa_order(K, L):
    """SA list in the same column order as `bandit_shuffled.make_shuffled`'s
    edge list, so per-edge loss/reward streams of shape (T, E) align with
    (T, |SA|) without permutation.

    `make_shuffled` iterates: for d in range(L), for u in layers[d],
    for v in layers[d+1] — i.e. enumerates by source layer, then by
    source-state within the layer, then by target-state.
    SA in `build_ssp` follows the same nesting (all_states is built layer
    by layer, and acts(s) returns range(K)), so the orderings agree.
    """
    ssp = build_ssp(K, L)
    return list(ssp['SA'])


# ---------------------------------------------------------------------------
# DP routines (loss space)
# ---------------------------------------------------------------------------

def _shift_toward_min(Pb, rad, nxt, V):
    if len(nxt) <= 1 or rad < 1e-12:
        return dict(Pb)
    ss = sorted(nxt, key=lambda s: V.get(s, 0.0))
    best = ss[0]
    Po = {s: Pb.get(s, 0.0) for s in nxt}
    bud = rad / 2.0
    for s in reversed(ss[1:]):
        if bud < 1e-15:
            break
        t = min(Po[s], bud)
        Po[s] -= t
        Po[best] += t
        bud -= t
    return Po


def optimistic_dp_loss(ssp, lf, conf):
    L_len = ssp['L']
    V = {s: 0.0 for s in ssp['layers'][L_len]}
    pi = {}
    for l in range(L_len - 1, -1, -1):
        for s in ssp['layers'][l]:
            bv, ba = math.inf, None
            for a in ssp['acts'](s):
                loss = lf.get((s, a), 0.0)
                Pb, rad, nxt = conf[(s, a)]
                Po = _shift_toward_min(Pb, rad, nxt, V)
                q = loss + sum(Po[s2] * V.get(s2, 0.0) for s2 in nxt)
                if q < bv:
                    bv, ba = q, a
            V[s] = bv
            pi[s] = ba
    return pi, V


def exact_dp_loss(ssp, lf, Pt):
    L_len = ssp['L']
    V = {s: 0.0 for s in ssp['layers'][L_len]}
    pi = {}
    for l in range(L_len - 1, -1, -1):
        for s in ssp['layers'][l]:
            bv, ba = math.inf, None
            for a in ssp['acts'](s):
                loss = lf.get((s, a), 0.0)
                q = loss
                for s2, p in Pt[(s, a)].items():
                    q += p * V.get(s2, 0.0)
                if q < bv:
                    bv, ba = q, a
            V[s] = bv
            pi[s] = ba
    return V, pi


# ---------------------------------------------------------------------------
# FPOP — full info on per-edge losses
# ---------------------------------------------------------------------------

def run_fpop(K=2, L=8, T=5000, delta=0.25, slip=0.0, seed=0,
             eta=None, conf_delta=0.05, losses_stream=None):
    """FPOP with full-information per-edge losses on the shuffled DAG.

    Returns the cumulative regret array (T,). Comparator: best fixed
    path in hindsight on the realised stream when `losses_stream` is
    given, else the fixed all-0 optimal path under Bernoulli draws.
    """
    ssp = build_ssp(K, L)
    Pt = build_P(ssp, slip)
    SA = ssp['SA']
    nSA = len(SA)

    if eta is None:
        eta = math.sqrt(math.log(max(K, 2)) / max(T, 1)) * 0.8

    rng = np.random.default_rng(seed)

    Lhat = {sa: 0.0 for sa in SA}
    Nt = {sa: 0 for sa in SA}
    Mt = {sa: defaultdict(int) for sa in SA}
    Ne = {sa: 0 for sa in SA}
    Me = {sa: {} for sa in SA}
    nc = {sa: 0 for sa in SA}
    Y = {sa: rng.exponential(eta) for sa in SA}
    ld = math.log(max(2.0, T * len(ssp['all_states']) * ssp['nA'] / conf_delta))

    opt_sa = ssp['opt_sa']
    use_hindsight = losses_stream is not None
    cum_losses_vec = np.zeros(nSA) if use_hindsight else None

    cum_alg = 0.0
    cum_opt = 0.0
    regret = np.zeros(T)

    for t in range(1, T + 1):

        conf = {}
        for (s, a) in SA:
            l = ssp['state_layer'][s]
            nxt = list(ssp['layers'][l + 1])
            n = Ne[(s, a)]
            if n == 0:
                Pb = {x: 1.0 / len(nxt) for x in nxt}
            else:
                Pb = {x: Me[(s, a)].get(x, 0) / n for x in nxt}
            rad = min(math.sqrt(2.0 * len(nxt) * ld / max(1, n)), 2.0)
            conf[(s, a)] = (Pb, rad, nxt)

        lf = {sa: Lhat[sa] - Y[sa] for sa in SA}
        pi, _ = optimistic_dp_loss(ssp, lf, conf)

        path = []
        x = ssp['S']
        for _l in range(ssp['L']):
            a = pi[x]
            tr = Pt[(x, a)]
            ns = list(tr.keys())
            ps = [tr[s2] for s2 in ns]
            x2 = ns[rng.choice(len(ns), p=ps)]
            path.append((x, a, x2))
            x = x2

        if losses_stream is not None:
            losses = losses_stream[t - 1]
        else:
            mu = np.where(ssp['opt_mask'] > 0, 0.0, delta)
            losses = (rng.random(nSA) < mu).astype(float)

        for sa in SA:
            Lhat[sa] += losses[ssp['sa_idx'][sa]]

        traversed_loss = 0.0
        for (s, a, _) in path:
            traversed_loss += losses[ssp['sa_idx'][(s, a)]]
        cum_alg += traversed_loss

        if use_hindsight:
            cum_losses_vec += losses
            lf_hind = {sa: cum_losses_vec[ssp['sa_idx'][sa]] for sa in SA}
            V_star, _ = exact_dp_loss(ssp, lf_hind, Pt)
            cum_opt = V_star[ssp['S']]
        else:
            opt_loss = 0.0
            for sa in opt_sa:
                opt_loss += losses[ssp['sa_idx'][sa]]
            cum_opt += opt_loss

        regret[t - 1] = cum_alg - cum_opt

        for (s, a, s2) in path:
            nc[(s, a)] += 1
            Nt[(s, a)] += 1
            Mt[(s, a)][s2] += 1

        trigger = any(nc[sa] >= max(1, Ne[sa]) for sa in SA if nc[sa] > 0)
        if trigger:
            for sa in SA:
                Ne[sa] = Nt[sa]
                Me[sa] = dict(Mt[sa])
            nc = {sa: 0 for sa in SA}
            Y = {sa: rng.exponential(eta) for sa in SA}

    return regret


if __name__ == "__main__":
    for K, L in [(2, 4), (2, 6), (2, 8), (3, 4)]:
        P = K ** (L - 1)
        r = run_fpop(K=K, L=L, T=5000, seed=0)
        print(f"K={K}, L={L}, P={P}: final regret={r[-1]:.1f}")
