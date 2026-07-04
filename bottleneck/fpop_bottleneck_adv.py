"""
fpop_bottleneck_adv.py — vendored copy of [fpop_bottleneck.py](fpop_bottleneck.py)
with adaptive-adversary support. Original stays byte-identical so prior
figures and scripts keep producing the same numbers.

Diff vs the original `run_fpop()`:
  - New parameter `reward_stream`: a callable returning the round-t reward
    row in [0,1] and exposing `observe_path(idx)` for adversary updates.
    Losses are computed internally as `1 - row` so the rest of the runner
    is unchanged.
  - Optional `sa_order`: when supplied, defines the column ordering of
    `reward_stream`'s output relative to the SSP's `SA` list.
"""
import math
from collections import defaultdict
import numpy as np

from fpop_bottleneck import (build_ssp, build_P, _layer_of,
                             optimistic_dp_loss, exact_dp_loss)


def run_fpop(W=4, T=5000, delta=0.25, slip=0.0, seed=0,
             eta=None, beta=0.0, gamma=0.0, conf_delta=0.05,
             losses_stream=None, reward_stream=None, sa_order=None):
    ssp = build_ssp(W)
    Pt = build_P(ssp, slip)
    SA = ssp['SA']
    nSA = len(SA)

    if eta is None:
        eta = math.sqrt(math.log(max(W * W, 2)) / T) * 0.8

    rng = np.random.default_rng(seed)

    Lhat = {sa: 0.0 for sa in SA}
    Nt = {sa: 0 for sa in SA}
    Mt = {sa: defaultdict(int) for sa in SA}
    Ne = {sa: 0 for sa in SA}
    Me = {sa: {} for sa in SA}
    nc = {sa: 0 for sa in SA}
    Y = {sa: rng.exponential(eta) for sa in SA}
    ld = math.log(max(2.0, T * len(ssp['all_states']) * ssp['nA'] / conf_delta))

    opt_mask = ssp['opt_mask']
    opt_sa = ssp['opt_sa']

    use_hindsight = (losses_stream is not None) or (reward_stream is not None)
    cum_losses_vec = np.zeros(nSA) if use_hindsight else None
    stream_callable = callable(reward_stream)
    sa_to_idx = ({sa: i for i, sa in enumerate(sa_order)}
                 if sa_order is not None else None)

    cum_alg = 0.0
    cum_opt = 0.0
    regret = np.zeros(T)

    for t in range(1, T + 1):

        conf = {}
        for (s, a) in SA:
            l = _layer_of(ssp, s)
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

        # Reach probabilities under the (deterministic at gamma=0) mixed policy
        reach = {s: 0.0 for s in ssp['all_states']}
        reach[ssp['S']] = 1.0
        q = {sa: 0.0 for sa in SA}
        for l in range(ssp['L']):
            for s in ssp['layers'][l]:
                if reach[s] < 1e-15: continue
                As = ssp['acts'](s); nA = len(As); a_pi = pi[s]
                for a in As:
                    prob_a = (gamma / nA) + (1 - gamma) * (1.0 if a == a_pi else 0.0)
                    q[(s, a)] += reach[s] * prob_a
                    for s2, p2 in Pt[(s, a)].items():
                        reach[s2] = reach.get(s2, 0.0) + reach[s] * prob_a * p2

        path = []
        x = ssp['S']
        for l in range(ssp['L']):
            As = ssp['acts'](x); a_pi = pi[x]
            if rng.random() < gamma:
                a = As[rng.integers(0, len(As))]
            else:
                a = a_pi
            tr = Pt[(x, a)]
            ns = list(tr.keys()); ps = [tr[s2] for s2 in ns]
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
            mu = np.where(opt_mask > 0, 0.0, delta)
            losses = (rng.random(nSA) < mu).astype(float)

        for sa in SA:
            Lhat[sa] += losses[ssp['sa_idx'][sa]]

        # Adaptive adversary feedback: tell it which column-indices
        # (in sa_order, if provided) the agent traversed.
        if stream_callable:
            if sa_to_idx is not None:
                idx = [sa_to_idx[(s, a)] for (s, a, _) in path]
            else:
                idx = [ssp['sa_idx'][(s, a)] for (s, a, _) in path]
            reward_stream.observe_path(idx)

        traversed_loss = 0.0
        for (s, a, _) in path:
            i = ssp['sa_idx'][(s, a)]
            traversed_loss += losses[i]
        cum_alg += traversed_loss

        if use_hindsight:
            cum_losses_vec += losses
            lf_hind = {sa: cum_losses_vec[ssp['sa_idx'][sa]] for sa in SA}
            V_star, _ = exact_dp_loss(ssp, lf_hind, Pt)
            cum_opt = V_star[ssp['S']]
        else:
            opt_loss = 0.0
            for sa in opt_sa:
                i = ssp['sa_idx'][sa]
                opt_loss += losses[i]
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
