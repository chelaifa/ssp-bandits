"""
fpop_shuffled_adv.py — vendored copy of [fpop_shuffled.py](fpop_shuffled.py)
with adaptive-adversary (per-edge EMA) support.

Diff vs the original `run_fpop()`:
  - `reward_stream`: callable returning the round-t reward row in [0,1]
    (length E) and exposing `observe_path(idx)` for the adversary to
    update its per-edge EMA. Losses are computed internally as
    `1 − reward[sa_to_idx[(s,a)]]`.
  - Optional `sa_order`: when supplied, defines the column ordering of
    `reward_stream`'s output relative to the SSP's `SA` list.

Same per-edge loss model as the original; same hindsight comparator
when a stream is supplied.
"""
import math
from collections import defaultdict
import numpy as np

from fpop_shuffled import (build_ssp, build_P, optimistic_dp_loss,
                            exact_dp_loss)


def run_fpop(K=2, L=8, T=5000, delta=0.25, slip=0.0, seed=0,
             eta=None, conf_delta=0.05,
             losses_stream=None, reward_stream=None, sa_order=None):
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

    use_hindsight = (losses_stream is not None) or (reward_stream is not None)
    cum_losses_vec = np.zeros(nSA) if use_hindsight else None
    stream_callable = callable(reward_stream)
    sa_to_idx = ({sa: i for i, sa in enumerate(sa_order)}
                 if sa_order is not None else None)

    opt_sa = ssp['opt_sa']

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

        if stream_callable:
            row = reward_stream(t - 1)
            if sa_to_idx is not None:
                losses = np.array([1.0 - row[sa_to_idx[sa]] for sa in SA])
            else:
                losses = 1.0 - np.asarray(row)
        elif losses_stream is not None:
            losses = losses_stream[t - 1]
        else:
            mu = np.where(ssp['opt_mask'] > 0, 0.0, delta)
            losses = (rng.random(nSA) < mu).astype(float)

        for sa in SA:
            Lhat[sa] += losses[ssp['sa_idx'][sa]]

        if stream_callable:
            if sa_to_idx is not None:
                idx = [sa_to_idx[(s, a)] for (s, a, _) in path]
            else:
                idx = [ssp['sa_idx'][(s, a)] for (s, a, _) in path]
            reward_stream.observe_path(idx)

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
