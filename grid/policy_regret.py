"""
policy_regret.py — counterfactual cumulative loss for "always play path j"
under the leader-punishing EMA adversary on a layered DAG.

Each candidate fixed path j has a deterministic counterfactual rollout:
the EMA on edges of path j grows toward 1, the EMA elsewhere stays 0, and
the emitted reward on each edge is clip(base − alpha · ema_j, 0, 1). Path
j's per-round loss increment is sum_{e ∈ j} (1 − reward_j(t, e)).

This is the deterministic-MDP lift of Arora–Dekel–Tewari 2012 policy
regret to shortest-path bandits on a slip=0 layered DAG.

The utility is topology-agnostic: pass M_sa as the (P, N_SA) path-edge
indicator in the same column ordering as base_stream and you get back
L[j, t] = cumulative counterfactual loss for path j after round t+1.
"""
import numpy as np


def counterfactual_losses_edge(base_stream, alpha, eta_adv, M_sa):
    """
    base_stream : (T, N) reward stream in [0, 1]
    alpha       : adversary penalty strength
    eta_adv     : EMA learning rate
    M_sa        : (P, N) binary indicator, 1 if edge/SA n is on path j

    Returns L : (P, T) ndarray, L[j, t] = path j's cumulative
    counterfactual loss after round t+1 under "always play j".
    """
    base = np.asarray(base_stream, dtype=float)
    T, N = base.shape
    P, N2 = M_sa.shape
    assert N == N2, f"column mismatch: base has {N}, M_sa has {N2}"

    ema = np.zeros((P, N))
    L = np.zeros((P, T))
    cum = np.zeros(P)
    one_minus_eta = 1.0 - eta_adv
    eta_indicator = eta_adv * M_sa

    for t in range(T):
        ema = one_minus_eta * ema + eta_indicator
        r_t = np.clip(base[t][None, :] - alpha * ema, 0.0, 1.0)
        loss_increment = (M_sa * (1.0 - r_t)).sum(axis=1)
        cum += loss_increment
        L[:, t] = cum

    return L


class RecordingAdversary:
    """Wraps an AdaptiveAdversary; captures every emitted row and every
    chosen-path index sequence so we can reconstruct cum_alg_loss(t) and
    feed the same trace to a counterfactual comparator.
    """
    def __init__(self, adv, T):
        self._adv = adv
        self.realized = np.zeros((T, adv.base.shape[1]))
        self.chosen = []

    @property
    def base(self):
        return self._adv.base

    def __call__(self, t):
        row = self._adv(t)
        self.realized[t] = row
        return row

    def observe_path(self, indices):
        self.chosen.append(np.asarray(indices, dtype=np.int64))
        self._adv.observe_path(indices)


def reconstruct_cum_alg_loss(realized, chosen):
    """cum_alg_loss(t) = Σ_{s≤t} Σ_{i ∈ chosen[s]} (1 − realized[s, i])."""
    T = realized.shape[0]
    out = np.zeros(T)
    s = 0.0
    for t, idx in enumerate(chosen):
        s += float(np.sum(1.0 - realized[t, idx]))
        out[t] = s
    return out


def realized_min_path_loss(realized, M_sa):
    """min_j of cumulative path-loss on the emitted (realized) stream.

    realized : (T, N) emitted reward rows produced under the adversary's
               actual EMA trajectory while the algorithm was running.
    M_sa     : (P, N) path-edge indicator.

    Returns (T,) — the best-fixed-path-in-hindsight comparator on the
    realized loss stream, evaluated cumulatively. This stays ≥ 0 against
    cum_alg in expectation, so policy regret = cum_alg − this is ≥ 0.
    """
    realized = np.asarray(realized, dtype=float)
    losses = 1.0 - realized                  # (T, N)
    cum_per_edge = np.cumsum(losses, axis=0) # (T, N)
    cum_per_path = cum_per_edge @ M_sa.T     # (T, P)
    return cum_per_path.min(axis=1)          # (T,)
