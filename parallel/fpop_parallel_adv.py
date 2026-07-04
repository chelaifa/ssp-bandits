"""
fpop_parallel_adv.py — vendored copy of [fpop_parallel.py](fpop_parallel.py)
with adaptive-adversary support. Original stays byte-identical.

Diff vs the original `run_fpop()`:
  - New parameter `reward_stream`: callable returning round-t reward row in
    [0,1] and exposing `observe_path(idx)` for adversary EMA updates. Loss
    is computed internally as `1 - row`.
  - Optional `sa_order`: ordered list of (s,a) tuples giving the canonical
    column ordering of `reward_stream`'s output (typically the bandit
    edge_list order k*L+d). FPOP looks up reward columns by mapping its own
    SA tuples through this list.
"""
import math
from collections import defaultdict
import numpy as np

from fpop_parallel import (build_ssp, build_P,
                           optimistic_dp_loss)


def run_fpop(K=20, L=6, T=5000, delta=0.25, slip=0.0, seed=0,
             eta=None, conf_delta=0.05,
             loss_stream=None, reward_stream=None, sa_order=None):
    ssp = build_ssp(K, L)
    Pt = build_P(ssp, slip)
    SA = ssp['SA']
    nSA = len(SA)
    sa_idx = ssp['sa_idx']

    if eta is None:
        eta = math.sqrt(math.log(max(K, 2)) / T) * 0.8

    rng = np.random.default_rng(seed)

    Lhat = {sa: 0.0 for sa in SA}
    Nt = {sa: 0 for sa in SA}
    Mt = {sa: defaultdict(int) for sa in SA}
    Ne = {sa: 0 for sa in SA}
    Me = {sa: {} for sa in SA}
    nc = {sa: 0 for sa in SA}
    Y = {sa: rng.exponential(eta) for sa in SA}
    ld = math.log(max(2.0, T * len(ssp['all_states']) * ssp['nA'] / conf_delta))

    stream_callable = callable(reward_stream)
    sa_to_idx = ({sa: i for i, sa in enumerate(sa_order)}
                 if sa_order is not None else None)

    cum_alg = 0.0
    cum_path_losses = np.zeros(K)
    regret = np.zeros(T)

    path_sas = []
    for k in range(K):
        sas = [(ssp['S'], k)]
        for d in range(1, L):
            sas.append((f"N({k},{d})", 0))
        path_sas.append(sas)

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
        elif loss_stream is not None:
            losses = loss_stream[t - 1]
        else:
            mu = np.where(ssp['opt_mask'] > 0, 0.0, delta)
            losses = (rng.random(nSA) < mu).astype(float)

        for sa in SA:
            Lhat[sa] += losses[sa_idx[sa]]

        if stream_callable:
            if sa_to_idx is not None:
                idx = [sa_to_idx[(s, a)] for (s, a, _) in path]
            else:
                idx = [sa_idx[(s, a)] for (s, a, _) in path]
            reward_stream.observe_path(idx)

        alg_loss = sum(losses[sa_idx[(s, a)]] for (s, a, _) in path)
        cum_alg += alg_loss
        for k in range(K):
            path_loss_k = sum(losses[sa_idx[sa]] for sa in path_sas[k])
            cum_path_losses[k] += path_loss_k
        regret[t - 1] = cum_alg - cum_path_losses.min()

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
