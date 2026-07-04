"""
FPOP on PARALLEL-PATHS DAG with FULL-INFORMATION feedback.

Same graph as script_parallel.py.  Formulated as a loop-free SSP:

    Layer 0:  {S}              — K actions (choose path k)
    Layer d:  {N(0,d), ..., N(K-1,d)}  for d = 1 .. L-1
                                — 1 forced action per node
    Layer L:  {T}              — terminal

With deterministic transitions (slip=0) the agent traverses the
selected path exactly.  The only real decision is at S.

Losses: same Bernoulli model as the bandit.
Full information: the agent observes losses on ALL (s,a) pairs after
each episode (matches Neu et al. 2012 and grid/fpop_grid.py).
Regret: cum_loss(algorithm) - cum_loss(best fixed path in hindsight).
"""
import math
import numpy as np
from collections import defaultdict


# ---------------------------------------------------------------------------
# SSP graph builder
# ---------------------------------------------------------------------------

def build_ssp(K, L):
    """Build the loop-free SSP for K parallel paths of length L."""
    S = "S"
    T = "T"

    # Layers: 0 = {S}, 1..L-1 = intermediate, L = {T}
    layers = {0: [S]}
    for d in range(1, L):
        layers[d] = [f"N({k},{d})" for k in range(K)]
    layers[L] = [T]

    all_states = [s for l in sorted(layers) for s in layers[l]]
    state_layer = {}
    for l, sts in layers.items():
        for s in sts:
            state_layer[s] = l

    def acts(s):
        l = state_layer[s]
        if l == L:
            return []
        if s == S:
            return list(range(K))       # choose which path
        return [0]                      # forced

    def succ(s, a):
        l = state_layer[s]
        if s == S:
            # action a = path index k -> go to N(k,1)
            return layers[1][a]
        # Intermediate N(k,d): determine k from the node name
        k = int(s.split("(")[1].split(",")[0])
        if l + 1 == L:
            return T
        return f"N({k},{l + 1})"

    # SA list and index
    SA = []
    for s in all_states:
        for a in acts(s):
            SA.append((s, a))
    sa_idx = {sa: i for i, sa in enumerate(SA)}

    # Optimal path = path 0.
    # Its state-actions: (S, 0), (N(0,1), 0), ..., (N(0,L-1), 0)
    opt_sa = set()
    opt_sa.add((S, 0))
    for d in range(1, L):
        opt_sa.add((f"N(0,{d})", 0))

    opt_mask = np.zeros(len(SA))
    for sa in opt_sa:
        opt_mask[sa_idx[sa]] = 1.0

    nA = max((len(acts(s)) for s in all_states if acts(s)), default=1)

    return dict(S=S, T=T, layers=layers, L=L, K=K,
                all_states=all_states, state_layer=state_layer,
                acts=acts, succ=succ, SA=SA, sa_idx=sa_idx,
                opt_sa=opt_sa, opt_mask=opt_mask, nA=nA)


def build_P(ssp, slip=0.0):
    """Transition model.  slip = 0 -> deterministic."""
    Pt = {}
    for (s, a) in ssp['SA']:
        tgt = ssp['succ'](s, a)
        l_next = ssp['state_layer'][tgt]
        nxt = ssp['layers'][l_next]
        others = [x for x in nxt if x != tgt]
        if not others or slip < 1e-12:
            Pt[(s, a)] = {tgt: 1.0}
        else:
            Pt[(s, a)] = {tgt: 1.0 - slip}
            for o in others:
                Pt[(s, a)][o] = slip / len(others)
    return Pt


# ---------------------------------------------------------------------------
# DP in LOSS space  (minimise)
# ---------------------------------------------------------------------------

def dp_loss(ssp, lf, Pt):
    """Exact loss-minimising DP under known transitions."""
    L = ssp['L']
    V = {s: 0.0 for s in ssp['layers'][L]}
    pi = {}
    for l in range(L - 1, -1, -1):
        for s in ssp['layers'][l]:
            bv, ba = math.inf, None
            for a in ssp['acts'](s):
                q = lf.get((s, a), 0.0)
                for s2, p2 in Pt[(s, a)].items():
                    q += p2 * V.get(s2, 0.0)
                if q < bv:
                    bv, ba = q, a
            V[s] = bv
            pi[s] = ba
    return V, pi


def optimistic_dp_loss(ssp, lf, conf):
    """DP with optimistic transitions (shift mass toward LOW-V successors)."""
    L = ssp['L']
    V = {s: 0.0 for s in ssp['layers'][L]}
    pi = {}
    for l in range(L - 1, -1, -1):
        for s in ssp['layers'][l]:
            bv, ba = math.inf, None
            for a in ssp['acts'](s):
                loss = lf.get((s, a), 0.0)
                Pb, rad, nxt = conf[(s, a)]
                Po = _shift_min(Pb, rad, nxt, V)
                q = loss + sum(Po[s2] * V.get(s2, 0.0) for s2 in nxt)
                if q < bv:
                    bv, ba = q, a
            V[s] = bv
            pi[s] = ba
    return pi, V


def _shift_min(Pb, rad, nxt, V):
    """Shift transition mass toward the lowest-V successor."""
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


# ---------------------------------------------------------------------------
# FPOP with semi-bandit feedback
# ---------------------------------------------------------------------------

def run_fpop(K=20, L=6, T=5000, delta=0.25, slip=0.0, seed=0,
             eta=None, conf_delta=0.05, loss_type="stochastic",
             loss_stream=None):
    """
    loss_type:
        "stochastic"  — Bernoulli(0) on optimal edges, Bernoulli(delta) on rest
        "adversarial"  — Uniform[0,1] on every edge every round
    Returns: regret array shape (T,).
    """
    ssp = build_ssp(K, L)
    Pt = build_P(ssp, slip)
    SA = ssp['SA']
    nSA = len(SA)

    if eta is None:
        # FPL perturbation scale for full-info FPOP. Hedge-style rate
        # eta ~ sqrt(log K / T); no 1/K factor since we no longer pay
        # the IW-variance penalty of semi-bandit.
        eta = math.sqrt(math.log(max(K, 2)) / T) * 0.8

    rng = np.random.default_rng(seed)

    # Cumulative loss per (s,a) — full-info: exact sum, no IW.
    Lhat = {sa: 0.0 for sa in SA}

    # Transition counters
    Nt = {sa: 0 for sa in SA}
    Mt = {sa: defaultdict(int) for sa in SA}
    Ne = {sa: 0 for sa in SA}
    Me = {sa: {} for sa in SA}
    nc = {sa: 0 for sa in SA}

    # FPL perturbation (on losses: subtract Y so lower-perturbed ⇒ favoured)
    Y = {sa: rng.exponential(eta) for sa in SA}

    ld = math.log(max(2.0, T * len(ssp['all_states']) * ssp['nA'] / conf_delta))

    opt_mask = ssp['opt_mask']
    opt_sa = ssp['opt_sa']
    sa_idx = ssp['sa_idx']

    cum_alg = 0.0
    cum_opt = 0.0
    # For adversarial: track cumulative loss per path to find best in hindsight
    cum_path_losses = np.zeros(K)
    regret = np.zeros(T)

    # Build path->SA mapping for fast regret computation
    path_sas = []
    for k in range(K):
        sas = [(ssp['S'], k)]
        for d in range(1, L):
            sas.append((f"N({k},{d})", 0))
        path_sas.append(sas)

    for t in range(1, T + 1):

        # ── confidence sets on transitions ──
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

        # ── perturbed planning ──
        lf = {sa: Lhat[sa] - Y[sa] for sa in SA}
        pi, _ = optimistic_dp_loss(ssp, lf, conf)

        # ── sample path ──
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

        # ── draw losses ──
        if loss_stream is not None:
            losses = loss_stream[t - 1]
        elif loss_type == "stochastic":
            mu = np.where(opt_mask > 0, 0.0, delta)
            losses = (rng.random(nSA) < mu).astype(float)
        else:
            losses = rng.random(nSA)

        # ── full-info: observe losses on ALL (s,a) ──
        for sa in SA:
            Lhat[sa] += losses[sa_idx[sa]]

        # ── regret ──
        alg_loss = sum(losses[sa_idx[(s, a)]] for (s, a, _) in path)
        cum_alg += alg_loss
        # Track per-path cumulative losses
        for k in range(K):
            path_loss_k = sum(losses[sa_idx[sa]] for sa in path_sas[k])
            cum_path_losses[k] += path_loss_k
        regret[t - 1] = cum_alg - cum_path_losses.min()

        # ── update transition counts ──
        for (s, a, s2) in path:
            nc[(s, a)] += 1
            Nt[(s, a)] += 1
            Mt[(s, a)][s2] += 1

        # ── epoch (doubling) ──
        trigger = any(nc[sa] >= max(1, Ne[sa]) for sa in SA if nc[sa] > 0)
        if trigger:
            for sa in SA:
                Ne[sa] = Nt[sa]
                Me[sa] = dict(Mt[sa])
            nc = {sa: 0 for sa in SA}
            Y = {sa: rng.exponential(eta) for sa in SA}

    return regret


def run_with_history(K=20, L=6, T=5000, delta=0.25, slip=0.0, seed=0,
                     eta=None, conf_delta=0.05, loss_stream=None,
                     checkpoints=None):
    """FPOP returning (regret, path_history, sa_visits, snapshots).

    - path_history: (T,) int array of chosen path index (0..K-1).
    - sa_visits: (|SA|,) cumulative (s,a) visit counts at T, ordered by SA.
    - snapshots: {t: sa_visits_at_t (shape |SA|)} at each checkpoint.
    """
    ssp = build_ssp(K, L)
    Pt = build_P(ssp, slip)
    SA = ssp['SA']
    nSA = len(SA)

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
    sa_idx = ssp['sa_idx']
    S = ssp['S']

    cum_alg = 0.0
    cum_path_losses = np.zeros(K)
    regret = np.zeros(T)
    path_history = np.zeros(T, dtype=np.int64)

    cp_set = set(int(c) for c in checkpoints) if checkpoints else set()
    snapshots = {}

    path_sas = []
    for k in range(K):
        sas = [(S, k)]
        for d in range(1, L):
            sas.append((f"N({k},{d})", 0))
        path_sas.append(sas)

    for t in range(1, T + 1):
        conf = {}
        for (s, a) in SA:
            l = ssp['state_layer'][s]
            nxt = list(ssp['layers'][l + 1])
            n = Ne[(s, a)]
            Pb = ({x: 1.0 / len(nxt) for x in nxt} if n == 0
                  else {x: Me[(s, a)].get(x, 0) / n for x in nxt})
            rad = min(math.sqrt(2.0 * len(nxt) * ld / max(1, n)), 2.0)
            conf[(s, a)] = (Pb, rad, nxt)

        lf = {sa: Lhat[sa] - Y[sa] for sa in SA}
        pi, _ = optimistic_dp_loss(ssp, lf, conf)

        path = []
        x = S
        a_at_S = None
        for _l in range(ssp['L']):
            a = pi[x]
            if x == S: a_at_S = a
            tr = Pt[(x, a)]
            ns = list(tr.keys())
            ps = [tr[s2] for s2 in ns]
            x2 = ns[rng.choice(len(ns), p=ps)]
            path.append((x, a, x2))
            x = x2

        path_history[t - 1] = a_at_S

        if loss_stream is not None:
            losses = loss_stream[t - 1]
        else:
            losses = rng.random(nSA)

        # full-info: observe all (s,a) losses
        for sa in SA:
            Lhat[sa] += losses[sa_idx[sa]]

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

        if t in cp_set:
            snapshots[t] = np.array([Nt[sa] for sa in SA], dtype=np.int64)

    sa_visits = np.array([Nt[sa] for sa in SA], dtype=np.int64)
    return regret, path_history, sa_visits, snapshots


def run_with_snapshots(K=20, L=6, T=5000, delta=0.25, slip=0.0, seed=0,
                        eta=None, conf_delta=0.05, loss_type="stochastic",
                        checkpoints=None):
    """FPOP snapshots of (edge_list, edge_vals, learned_edges, true_opt_edges)
    using per-(s,a) visit counts as edge values."""
    if checkpoints is None:
        checkpoints = [max(1, T // 4), max(1, T // 2), max(1, 3 * T // 4), T]
    checkpoints = sorted(set(int(c) for c in checkpoints))
    cp_set = set(checkpoints)

    ssp = build_ssp(K, L)
    Pt = build_P(ssp, slip)
    SA = ssp['SA']
    nSA = len(SA)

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

    edge_list = [(s, ssp['succ'](s, a)) for (s, a) in SA]
    opt_edges = [(s, ssp['succ'](s, a)) for (s, a) in ssp['opt_sa']]

    snapshots = {}
    path_choices = np.zeros(T, dtype=np.int64)  # path index k chosen each round

    for t in range(1, T + 1):
        conf = {}
        for (s, a) in SA:
            l = ssp['state_layer'][s]
            nxt = list(ssp['layers'][l + 1])
            n = Ne[(s, a)]
            Pb = ({x: 1.0 / len(nxt) for x in nxt} if n == 0
                  else {x: Me[(s, a)].get(x, 0) / n for x in nxt})
            rad = min(math.sqrt(2.0 * len(nxt) * ld / max(1, n)), 2.0)
            conf[(s, a)] = (Pb, rad, nxt)

        lf = {sa: Lhat[sa] - Y[sa] for sa in SA}
        pi, _ = optimistic_dp_loss(ssp, lf, conf)
        path_choices[t - 1] = int(pi[ssp['S']])

        path = []
        x = ssp['S']
        for _l in range(ssp['L']):
            a = pi[x]; tr = Pt[(x, a)]
            ns = list(tr.keys()); ps = [tr[s2] for s2 in ns]
            x2 = ns[rng.choice(len(ns), p=ps)]
            path.append((x, a, x2)); x = x2

        if loss_type == "stochastic":
            mu = np.where(ssp['opt_mask'] > 0, 0.0, delta)
            losses = (rng.random(nSA) < mu).astype(float)
        else:
            losses = rng.random(nSA)
        # full-info: observe all (s,a) losses
        for sa in SA:
            Lhat[sa] += losses[ssp['sa_idx'][sa]]

        for (s, a, s2) in path:
            nc[(s, a)] += 1; Nt[(s, a)] += 1; Mt[(s, a)][s2] += 1
        if any(nc[sa] >= max(1, Ne[sa]) for sa in SA if nc[sa] > 0):
            for sa in SA:
                Ne[sa] = Nt[sa]; Me[sa] = dict(Mt[sa])
            nc = {sa: 0 for sa in SA}
            Y = {sa: rng.exponential(eta) for sa in SA}

        if t in cp_set:
            visits = np.array([Nt[sa] for sa in SA], dtype=float)
            vmax = max(visits.max(), 1.0)
            edge_vals = visits / vmax
            modal_k = int(np.bincount(path_choices[:t], minlength=K).argmax())
            learned_edges = []
            xl = ssp['S']
            al = modal_k
            for _ in range(ssp['L']):
                nxt = ssp['succ'](xl, al)
                learned_edges.append((xl, nxt))
                xl = nxt
                al = 0  # forced action in intermediate layers
            snapshots[t] = dict(edge_list=list(edge_list),
                                 edge_vals=edge_vals,
                                 learned_edges=learned_edges,
                                 true_opt_edges=list(opt_edges),
                                 K=K, L=L)

    return snapshots, checkpoints


