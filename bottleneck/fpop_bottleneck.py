"""
FPOP (follow the perturbed optimistic policy) on the BOTTLENECK DAG,
with FULL-INFORMATION feedback (matches grid/fpop_grid.py and
parallel/fpop_parallel.py).

Graph: same bottleneck structure as script_bottleneck.py.
Formulated as a loop-free SSP:
    Layer 0: {S}      actions: W (choose A_i)
    Layer 1: {A_i}    action: 1 forced (go to B)
    Layer 2: {B}      actions: W (choose C_j)
    Layer 3: {C_j}    action: 1 forced (go to T)
    Layer 4: {T}      terminal

Total state-action pairs in SA: W (at S) + W (at A_i) + W (at B) + W (at C_j) = 4W
(equal to the number of edges in the bandit version).

LOSSES (same as script_bottleneck.py): Bernoulli edge losses, optimal path
edges mean 0, others mean delta=0.25. Each state-action corresponds to
exactly one edge, so losses map one-to-one.

FULL-INFORMATION feedback: after each episode the agent observes losses
on ALL (s,a) pairs, as in Neu et al. 2012. No importance weighting and
no uniform-exploration mixing — the FPL perturbation Y alone drives
exploration. We work in LOSS space (minimise); equivalently the FPOP
paper's "reward" is (1 - loss).

Comparator: best fixed path in hindsight (identical to the bandit).
"""
import math
import numpy as np
from collections import defaultdict


# ---------------------------------------------------------------------------
# Bottleneck SSP setup
# ---------------------------------------------------------------------------

def build_ssp(W):
    """Returns dict with layers, states, actions, next-state lookup."""
    S   = ("S",)
    B   = ("B",)
    Tk  = ("T",)
    A   = [("A", i) for i in range(W)]
    C   = [("C", j) for j in range(W)]

    layers = {0: [S], 1: A, 2: [B], 3: C, 4: [Tk]}
    L = 4
    all_states = [s for l in range(L + 1) for s in layers[l]]

    # Actions: at S, W actions indexed by i (go to A_i)
    #          at A_i, 1 action (go to B)
    #          at B,  W actions indexed by j (go to C_j)
    #          at C_j, 1 action (go to T)
    def acts(s):
        if s == S:       return list(range(W))
        if s in A:       return [0]
        if s == B:       return list(range(W))
        if s in C:       return [0]
        return []

    def succ(s, a):
        if s == S:  return A[a]
        if s in A:  return B
        if s == B:  return C[a]
        if s in C:  return Tk
        return None

    SA = []
    for s in all_states:
        if s == Tk: continue
        for a in acts(s):
            SA.append((s, a))

    # edge index = state-action index (1-to-1 on this DAG)
    sa_idx = {sa: i for i, sa in enumerate(SA)}

    # Designate the optimal path: A[0] -> B -> C[0] -> T
    # -> optimal (s,a): (S,0), (A[0],0), (B,0), (C[0],0)
    opt_sa = {(S, 0), (A[0], 0), (B, 0), (C[0], 0)}
    opt_mask = np.zeros(len(SA))
    for sa in opt_sa: opt_mask[sa_idx[sa]] = 1.0

    nA = max((len(acts(s)) for s in all_states if acts(s)), default=1)

    return dict(S=S, B=B, T=Tk, A=A, C=C,
                layers=layers, L=L, all_states=all_states,
                acts=acts, succ=succ, SA=SA, sa_idx=sa_idx,
                opt_mask=opt_mask, opt_sa=opt_sa, W=W, nA=nA)


def build_P(ssp, slip=0.0):
    """True transition model. slip=0 -> deterministic."""
    P = {}
    for (s, a) in ssp['SA']:
        tgt = ssp['succ'](s, a)
        # Find other states in next layer
        # Determine next layer
        l_next = None
        for l, states in ssp['layers'].items():
            if tgt in states: l_next = l; break
        nxt = list(ssp['layers'][l_next])
        others = [x for x in nxt if x != tgt]
        if not others or slip < 1e-12:
            P[(s, a)] = {tgt: 1.0}
        else:
            P[(s, a)] = {tgt: 1.0 - slip}
            for o in others:
                P[(s, a)][o] = slip / len(others)
    return P


# ---------------------------------------------------------------------------
# DP routines (work in LOSS space — minimise expected cumulative loss)
# ---------------------------------------------------------------------------

def _layer_of(ssp, s):
    for l, states in ssp['layers'].items():
        if s in states: return l
    return None


def optimistic_dp_loss(ssp, lf, conf):
    """Backward induction finding policy minimising cumulative loss,
    using PESSIMISTIC transition shifts (since we have losses, the
    'optimistic' choice is the transition that MINIMISES losses).

    lf[sa] = estimated cumulative loss at state-action sa
    conf[sa] = (Pb, rad, nxt)
    """
    L = ssp['L']
    V = {s: 0.0 for s in ssp['layers'][L]}
    pi = {}
    for l in range(L - 1, -1, -1):
        for s in ssp['layers'][l]:
            bv, ba = math.inf, None
            for a in ssp['acts'](s):
                loss = lf.get((s, a), 0.0)
                Pb, rad, nxt = conf[(s, a)]
                # Shift mass toward LOW-V next states
                Po = _shift_toward_min(Pb, rad, nxt, V)
                q = loss + sum(Po[s2] * V.get(s2, 0.0) for s2 in nxt)
                if q < bv:
                    bv, ba = q, a
            V[s] = bv
            pi[s] = ba
    return pi, V


def _shift_toward_min(Pb, rad, nxt, V):
    if len(nxt) <= 1 or rad < 1e-12:
        return dict(Pb)
    ss = sorted(nxt, key=lambda s: V.get(s, 0.0))
    best = ss[0]  # smallest V
    Po = {s: Pb.get(s, 0.0) for s in nxt}
    bud = rad / 2.0
    for s in reversed(ss[1:]):
        if bud < 1e-15: break
        t = min(Po[s], bud)
        Po[s] -= t
        Po[best] += t
        bud -= t
    return Po


def exact_dp_loss(ssp, lf, Pt):
    """Optimal LOSS-minimising policy under known transitions."""
    L = ssp['L']
    V = {s: 0.0 for s in ssp['layers'][L]}
    pi = {}
    for l in range(L - 1, -1, -1):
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
# FPOP with full-information feedback
# ---------------------------------------------------------------------------

def run_fpop(W=4, T=5000, delta=0.25, slip=0.0, seed=0,
             eta=None, beta=0.0, gamma=0.0, conf_delta=0.05,
             losses_stream=None):
    """FPOP with full-information feedback (matches grid/fpop_grid.py).

    Args:
        W: bottleneck width
        T: horizon
        delta: loss gap (edge loss means: 0 for optimal, delta otherwise)
        slip: transition noise (0 = deterministic)
        eta: FPL perturbation scale (auto if None) — Hedge-style sqrt(log(W^2)/T)
        beta: kept for backward compat; unused under full info
        gamma: kept for backward compat; unused under full info (0 = no mixing)
        losses_stream: optional (T, |SA|) array of pre-drawn losses

    Returns:
        regret array (T,)
    """
    ssp = build_ssp(W)
    Pt = build_P(ssp, slip)
    SA = ssp['SA']
    nSA = len(SA)

    if eta is None:
        # Full-info Hedge-style rate; no 1/nSA factor (no IW variance).
        eta = math.sqrt(math.log(max(W * W, 2)) / T) * 0.8

    rng = np.random.default_rng(seed)

    # ---- bookkeeping ----
    # cumulative IMPORTANCE-WEIGHTED loss estimates per (s,a)
    Lhat = {sa: 0.0 for sa in SA}

    # For transition learning (as in original FPOP)
    Nt = {sa: 0 for sa in SA}
    Mt = {sa: defaultdict(int) for sa in SA}
    Ne = {sa: 0 for sa in SA}
    Me = {sa: {} for sa in SA}
    nc = {sa: 0 for sa in SA}

    # FPL perturbations (on losses: subtract Y to bias toward lower losses)
    Y = {sa: rng.exponential(eta) for sa in SA}

    ld = math.log(max(2.0, T * len(ssp['all_states']) * ssp['nA'] / conf_delta))

    opt_mask = ssp['opt_mask']

    cum_alg = 0.0
    cum_opt = 0.0
    regret = np.zeros(T)

    # Pre-compute path info for comparator.
    # Default: fixed optimal path (S,0)->(A0,0)->(B,0)->(C0,0).
    # When losses_stream is supplied we switch to best-fixed-path-in-hindsight
    # on the realised stream (matches the grid's fair setup).
    opt_sa = ssp['opt_sa']
    use_hindsight = losses_stream is not None
    cum_losses_vec = np.zeros(nSA) if use_hindsight else None

    # ---- enumerate paths to compute visit probabilities q(s,a) ----
    # On this DAG, q(s,a) = Pr[path goes through (s,a)].
    # Under the mixed policy pi_t (deterministic per round) plus uniform
    # mixing gamma, we compute q from the ACTUAL probabilities the
    # algorithm induces. For semi-bandit estimators, q(s,a) must be
    # a lower-bound on the true visit probability.

    for t in range(1, T + 1):

        # ── Step 1: confidence sets on transitions ──
        conf = {}
        for (s, a) in SA:
            # Identify next layer
            l = _layer_of(ssp, s)
            nxt = list(ssp['layers'][l + 1])
            n = Ne[(s, a)]
            if n == 0:
                Pb = {x: 1.0 / len(nxt) for x in nxt}
            else:
                Pb = {x: Me[(s, a)].get(x, 0) / n for x in nxt}
            rad = min(math.sqrt(2.0 * len(nxt) * ld / max(1, n)), 2.0)
            conf[(s, a)] = (Pb, rad, nxt)

        # ── Step 2: perturbed loss for planning ──
        # lf[sa] = Lhat[sa] - Y[sa]  (subtract perturbation -> tie-break toward explored actions
        # the way FPL does; on losses, we want to encourage trying under-explored actions
        # so we ADD a negative bias, equivalently subtract Y from loss)
        lf = {sa: Lhat[sa] - Y[sa] for sa in SA}
        pi, _ = optimistic_dp_loss(ssp, lf, conf)

        # ── Step 3: traverse path under pi, with uniform exploration mixing ──
        # With prob gamma, pick a uniformly random action at each state;
        # with prob (1-gamma), follow pi. Compute q(s,a) = visit prob.
        # On a layered DAG with layer-dependent actions we compute q in closed form.

        # Reach probabilities under the mixed policy
        reach = {s: 0.0 for s in ssp['all_states']}
        reach[ssp['S']] = 1.0
        # q(s,a) = reach(s) * policy(a | s)
        q = {sa: 0.0 for sa in SA}

        for l in range(ssp['L']):
            for s in ssp['layers'][l]:
                if reach[s] < 1e-15: continue
                As = ssp['acts'](s)
                nA = len(As)
                a_pi = pi[s]
                for a in As:
                    prob_a = (gamma / nA) + (1 - gamma) * (1.0 if a == a_pi else 0.0)
                    q[(s, a)] += reach[s] * prob_a
                    # Transition: use TRUE P to compute reach (this is what
                    # the sampler will see; for the estimator we use q directly).
                    for s2, p2 in Pt[(s, a)].items():
                        reach[s2] = reach.get(s2, 0.0) + reach[s] * prob_a * p2

        # ── Step 4: sample a path ──
        path = []
        x = ssp['S']
        for l in range(ssp['L']):
            As = ssp['acts'](x)
            a_pi = pi[x]
            # pick action
            if rng.random() < gamma:
                a = As[rng.integers(0, len(As))]
            else:
                a = a_pi
            # sample next state under true transitions
            tr = Pt[(x, a)]
            ns = list(tr.keys())
            ps = [tr[s2] for s2 in ns]
            x2 = ns[rng.choice(len(ns), p=ps)]
            path.append((x, a, x2))
            x = x2

        # ── Step 5: draw / read losses ──
        if losses_stream is not None:
            losses = losses_stream[t - 1]   # shape (nSA,)
        else:
            # Bernoulli losses per (s,a), optimal = 0, others = delta
            mu = np.where(opt_mask > 0, 0.0, delta)
            losses = (rng.random(nSA) < mu).astype(float)

        # ── Step 6: full-info — observe losses on ALL (s,a) ──
        for sa in SA:
            Lhat[sa] += losses[ssp['sa_idx'][sa]]

        # ── Step 7: track regret ──
        # Algorithm's incurred loss = sum of true losses over traversed edges
        traversed_loss = 0.0
        for (s, a, _) in path:
            i = ssp['sa_idx'][(s, a)]
            traversed_loss += losses[i]
        cum_alg += traversed_loss

        if use_hindsight:
            # Best fixed path in hindsight on the realised cumulative losses,
            # computed exactly via DP on the known transition model Pt.
            cum_losses_vec += losses
            lf_hind = {sa: cum_losses_vec[ssp['sa_idx'][sa]] for sa in SA}
            V_star, _ = exact_dp_loss(ssp, lf_hind, Pt)
            cum_opt = V_star[ssp['S']]
        else:
            # Comparator = loss on the fixed optimal path under this round's losses
            opt_loss = 0.0
            for sa in opt_sa:
                i = ssp['sa_idx'][sa]
                opt_loss += losses[i]
            cum_opt += opt_loss

        regret[t - 1] = cum_alg - cum_opt

        # ── Step 8: update transition counts ──
        for (s, a, s2) in path:
            nc[(s, a)] += 1
            Nt[(s, a)] += 1
            Mt[(s, a)][s2] += 1

        # ── Step 9: epoch management (doubling) ──
        trigger = any(nc[sa] >= max(1, Ne[sa]) for sa in SA if nc[sa] > 0)
        if trigger:
            for sa in SA:
                Ne[sa] = Nt[sa]
                Me[sa] = dict(Mt[sa])
            nc = {sa: 0 for sa in SA}
            Y = {sa: rng.exponential(eta) for sa in SA}

    return regret


def run_with_history(W=4, T=5000, delta=0.25, slip=0.0, seed=0,
                     eta=None, beta=1e-3, gamma=None,
                     losses_stream=None, checkpoints=None):
    """FPOP with per-round path + sa_visits tracking.

    Returns (regret, path_history, sa_visits, snapshots) where:
      - path_history: (T,) int array of chosen path index (i*W + j).
      - sa_visits: (nSA,) cumulative (s,a) visit counts at T, ordered by SA.
      - snapshots: {t: sa_visits_at_t (shape nSA)} at each checkpoint.
    """
    ssp = build_ssp(W)
    Pt = build_P(ssp, slip)
    SA = ssp['SA']
    nSA = len(SA)

    if eta is None:
        eta = math.sqrt(math.log(max(W * W, 2)) / T) * 0.8
    if gamma is None:
        gamma = 0.0   # full info — no uniform mixing

    rng = np.random.default_rng(seed)
    Lhat = {sa: 0.0 for sa in SA}
    Nt = {sa: 0 for sa in SA}
    Mt = {sa: defaultdict(int) for sa in SA}
    Ne = {sa: 0 for sa in SA}
    Me = {sa: {} for sa in SA}
    nc = {sa: 0 for sa in SA}
    Y = {sa: rng.exponential(eta) for sa in SA}
    ld = math.log(max(2.0, T * len(ssp['all_states']) * ssp['nA'] / 0.05))
    opt_mask = ssp['opt_mask']
    opt_sa = ssp['opt_sa']
    use_hindsight = losses_stream is not None
    cum_losses_vec = np.zeros(nSA) if use_hindsight else None

    cum_alg = 0.0
    cum_opt = 0.0
    regret = np.zeros(T)
    path_history = np.zeros(T, dtype=np.int64)
    S = ssp['S']; B = ssp['B']

    cp_set = set(int(c) for c in checkpoints) if checkpoints else set()
    snapshots = {}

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

        # Compute q (visit probabilities)
        reach = {s: 0.0 for s in ssp['all_states']}
        reach[S] = 1.0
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

        # Sample path
        path = []
        x = S
        a_at_S = None
        a_at_B = None
        for l in range(ssp['L']):
            As = ssp['acts'](x); a_pi = pi[x]
            if rng.random() < gamma:
                a = As[rng.integers(0, len(As))]
            else:
                a = a_pi
            if x == S: a_at_S = a
            if x == B: a_at_B = a
            tr = Pt[(x, a)]
            ns = list(tr.keys()); ps = [tr[s2] for s2 in ns]
            x2 = ns[rng.choice(len(ns), p=ps)]
            path.append((x, a, x2)); x = x2

        # Path index: i*W + j
        path_history[t - 1] = a_at_S * W + a_at_B

        # Losses
        if losses_stream is not None:
            losses = losses_stream[t - 1]
        else:
            mu = np.where(opt_mask > 0, 0.0, delta)
            losses = (rng.random(nSA) < mu).astype(float)

        # full-info: observe all (s,a) losses
        for sa in SA:
            Lhat[sa] += losses[ssp['sa_idx'][sa]]

        traversed_loss = 0.0
        for (s, a, _) in path:
            i = ssp['sa_idx'][(s, a)]
            traversed_loss += losses[i]
        cum_alg += traversed_loss

        if use_hindsight:
            cum_losses_vec += losses
            lf_hind = {sa: cum_losses_vec[ssp['sa_idx'][sa]] for sa in SA}
            V_star, _ = exact_dp_loss(ssp, lf_hind, Pt)
            cum_opt = V_star[S]
        else:
            opt_loss = 0.0
            for sa in opt_sa:
                i = ssp['sa_idx'][sa]
                opt_loss += losses[i]
            cum_opt += opt_loss
        regret[t - 1] = cum_alg - cum_opt

        for (s, a, s2) in path:
            nc[(s, a)] += 1; Nt[(s, a)] += 1; Mt[(s, a)][s2] += 1

        trigger = any(nc[sa] >= max(1, Ne[sa]) for sa in SA if nc[sa] > 0)
        if trigger:
            for sa in SA:
                Ne[sa] = Nt[sa]; Me[sa] = dict(Mt[sa])
            nc = {sa: 0 for sa in SA}
            Y = {sa: rng.exponential(eta) for sa in SA}

        if t in cp_set:
            snapshots[t] = np.array([Nt[sa] for sa in SA], dtype=np.int64)

    sa_visits = np.array([Nt[sa] for sa in SA], dtype=np.int64)
    return regret, path_history, sa_visits, snapshots


def run_with_snapshots(W=4, T=5000, delta=0.25, slip=0.0, seed=0,
                        eta=None, beta=1e-3, gamma=None, checkpoints=None):
    """FPOP variant that captures snapshots of (edge_list, edge_vals,
    learned_edges, true_opt_edges) at specified checkpoint steps.
    edge_vals = normalised visit count per (s,a) since each (s,a)
    corresponds to exactly one edge on the bottleneck DAG."""
    if checkpoints is None:
        checkpoints = [max(1, T // 4), max(1, T // 2), max(1, 3 * T // 4), T]
    checkpoints = sorted(set(int(c) for c in checkpoints))
    cp_set = set(checkpoints)

    ssp = build_ssp(W)
    Pt = build_P(ssp, slip)
    SA = ssp['SA']
    nSA = len(SA)

    if eta is None:
        eta = math.sqrt(math.log(max(W * W, 2)) / T) * 0.8
    if gamma is None:
        gamma = 0.0   # full info — no uniform mixing

    rng = np.random.default_rng(seed)
    Lhat = {sa: 0.0 for sa in SA}
    Nt = {sa: 0 for sa in SA}
    Mt = {sa: defaultdict(int) for sa in SA}
    Ne = {sa: 0 for sa in SA}
    Me = {sa: {} for sa in SA}
    nc = {sa: 0 for sa in SA}
    Y = {sa: rng.exponential(eta) for sa in SA}
    ld = math.log(max(2.0, T * len(ssp['all_states']) * ssp['nA'] / 0.05))

    # Edge list (u,v) in the same format as the bandit: (s, succ(s,a))
    edge_list = [(s, ssp['succ'](s, a)) for (s, a) in SA]
    opt_edges = [(s, ssp['succ'](s, a)) for (s, a) in ssp['opt_sa']]

    snapshots = {}

    for t in range(1, T + 1):
        conf = {}
        for (s, a) in SA:
            l = _layer_of(ssp, s)
            nxt = list(ssp['layers'][l + 1])
            n = Ne[(s, a)]
            Pb = ({x: 1.0 / len(nxt) for x in nxt} if n == 0
                  else {x: Me[(s, a)].get(x, 0) / n for x in nxt})
            rad = min(math.sqrt(2.0 * len(nxt) * ld / max(1, n)), 2.0)
            conf[(s, a)] = (Pb, rad, nxt)

        lf = {sa: Lhat[sa] - Y[sa] for sa in SA}
        pi, _ = optimistic_dp_loss(ssp, lf, conf)

        # compute visit probs q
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
        for _l in range(ssp['L']):
            As = ssp['acts'](x); a_pi = pi[x]
            a = As[rng.integers(0, len(As))] if rng.random() < gamma else a_pi
            tr = Pt[(x, a)]
            ns = list(tr.keys()); ps = [tr[s2] for s2 in ns]
            x2 = ns[rng.choice(len(ns), p=ps)]
            path.append((x, a, x2))
            x = x2

        mu = np.where(ssp['opt_mask'] > 0, 0.0, delta)
        losses = (rng.random(nSA) < mu).astype(float)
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
            # Learned path = follow pi from S
            learned_edges = []
            xl = ssp['S']
            for _ in range(ssp['L']):
                al = pi.get(xl)
                if al is None: break
                nxt = ssp['succ'](xl, al)
                learned_edges.append((xl, nxt))
                xl = nxt
            snapshots[t] = dict(edge_list=list(edge_list),
                                 edge_vals=edge_vals,
                                 learned_edges=learned_edges,
                                 true_opt_edges=list(opt_edges),
                                 W=W)

    return snapshots, checkpoints


