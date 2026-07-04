"""
Shared graph-visualisation helpers for the comparison scripts.

Each draw_* function renders the graph topology, colouring edges by an
"edge value" array (typically q_e for Bandit, or per-edge visit counts
for FPOP), highlighting the learned path in gold and the true optimum
in blue. This is a generalisation of grid/bandit_grid.py:draw_grid.

Conventions
-----------
- RdYlGn colormap for edge values (normalised to [0, 1]).
- Gold halo on learned-path edges.
- Blue halo on true-optimum edges.
- Green source, red sink.

All functions accept a matplotlib Axes to draw onto. `edge_vals` is a
dict {(u, v): float} or a parallel list aligned with `edge_list`.
"""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.cm import ScalarMappable
from matplotlib.lines import Line2D


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _edge_val(edge_vals, e, edge_list=None):
    """Uniform accessor: edge_vals may be dict or list aligned w/ edge_list."""
    if isinstance(edge_vals, dict):
        return float(edge_vals.get(e, 0.0))
    if edge_list is not None:
        i = edge_list.index(e)
        return float(edge_vals[i])
    raise ValueError("edge_vals list requires edge_list")


def _norm_vals(edge_vals, edge_list):
    """Return (vmin, vmax) for the colormap normalisation."""
    if isinstance(edge_vals, dict):
        arr = np.array(list(edge_vals.values()), dtype=float)
    else:
        arr = np.asarray(edge_vals, dtype=float)
    if arr.size == 0 or arr.max() - arr.min() < 1e-12:
        return 0.0, 1.0
    return float(arr.min()), float(arr.max())


def _draw_edge(ax, p1, p2, val, norm, cmap,
               is_learned, is_opt, show_label=True, label_offset=(0.0, 0.0)):
    x1, y1 = p1; x2, y2 = p2
    color = cmap(norm(val))
    lw = 1.2 + 5.5 * norm(val)

    if is_opt:
        ax.plot([x1, x2], [y1, y2], color="#3498db",
                lw=lw + 6, solid_capstyle="round", zorder=1, alpha=0.45)
    if is_learned:
        ax.plot([x1, x2], [y1, y2], color="gold",
                lw=lw + 3, solid_capstyle="round", zorder=2, alpha=0.85)

    ax.plot([x1, x2], [y1, y2], color=color,
            lw=lw, solid_capstyle="round", zorder=3)

    if show_label:
        mx = (x1 + x2) / 2 + label_offset[0]
        my = (y1 + y2) / 2 + label_offset[1]
        ax.text(mx, my, f"{val:.2f}", fontsize=6,
                ha="center", va="center", zorder=5,
                bbox=dict(boxstyle="round,pad=0.1", facecolor="white",
                          alpha=0.75, edgecolor="none"))


def _finish(ax, cmap, norm, cbar_label, title, legend_loc="lower right"):
    legend_elements = [
        Line2D([0], [0], color="gold",    lw=4, label="Learned"),
        Line2D([0], [0], color="#3498db", lw=4, alpha=0.6, label="True optimum"),
    ]
    ax.legend(handles=legend_elements, fontsize=6, loc=legend_loc)
    sm = ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    plt.colorbar(sm, ax=ax, label=cbar_label, shrink=0.7)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title(title, fontsize=9)


# ---------------------------------------------------------------------------
# Grid (n x n DAG, right/down edges)
# ---------------------------------------------------------------------------

def draw_grid(ax, edge_list, edge_vals, learned_edges, true_opt_edges,
              n=4, title="", cbar_label="$q_e$"):
    learned_set = set(learned_edges) if learned_edges else set()
    opt_set = set(true_opt_edges) if true_opt_edges else set()

    cmap = plt.cm.RdYlGn
    vmin, vmax = _norm_vals(edge_vals, edge_list)
    norm = Normalize(vmin=vmin, vmax=vmax)

    for ei, (u, v) in enumerate(edge_list):
        r1, c1 = u; r2, c2 = v
        val = _edge_val(edge_vals, (u, v), edge_list)
        off = (0, 0.16) if r1 == r2 else (0.16, 0)
        _draw_edge(ax, (c1, r1), (c2, r2), val, norm, cmap,
                   (u, v) in learned_set, (u, v) in opt_set,
                   label_offset=off)

    src = (0, 0); snk = (n - 1, n - 1)
    for r in range(n):
        for c in range(n):
            col = "#2ecc71" if (r, c) == src else \
                  "#e74c3c" if (r, c) == snk else "steelblue"
            ax.plot(c, r, "o", color=col, ms=8, zorder=6)

    ax.set_xlim(-0.6, n - 0.4); ax.set_ylim(-0.6, n - 0.4)
    _finish(ax, cmap, norm, cbar_label, title)


# ---------------------------------------------------------------------------
# Bottleneck (5 layers: S, W A-nodes, B, W C-nodes, T)
# ---------------------------------------------------------------------------

def draw_bottleneck(ax, edge_list, edge_vals, learned_edges, true_opt_edges,
                    W=4, title="", cbar_label="$q_e$"):
    learned_set = set(learned_edges) if learned_edges else set()
    opt_set = set(true_opt_edges) if true_opt_edges else set()

    S = ("S",); B = ("B",); Tk = ("T",)
    A = [("A", i) for i in range(W)]
    C = [("C", j) for j in range(W)]

    pos = {S: (0, 0), B: (2, 0), Tk: (4, 0)}
    ys = np.linspace(-(W - 1) / 2.0, (W - 1) / 2.0, W)
    for i, ai in enumerate(A): pos[ai] = (1, ys[i])
    for j, cj in enumerate(C): pos[cj] = (3, ys[j])

    cmap = plt.cm.RdYlGn
    vmin, vmax = _norm_vals(edge_vals, edge_list)
    norm = Normalize(vmin=vmin, vmax=vmax)

    for (u, v) in edge_list:
        val = _edge_val(edge_vals, (u, v), edge_list)
        _draw_edge(ax, pos[u], pos[v], val, norm, cmap,
                   (u, v) in learned_set, (u, v) in opt_set,
                   show_label=(W <= 4))

    for node, (x, y) in pos.items():
        col = "#2ecc71" if node == S else "#e74c3c" if node == Tk else \
              ("#9b59b6" if node == B else "steelblue")
        ax.plot(x, y, "o", color=col, ms=9, zorder=6)
    ax.text(pos[S][0], pos[S][1] - (W / 2.0 + 0.35), "S",
            ha="center", va="top", fontsize=9, fontweight="bold")
    ax.text(pos[Tk][0], pos[Tk][1] - (W / 2.0 + 0.35), "T",
            ha="center", va="top", fontsize=9, fontweight="bold")
    ax.text(pos[B][0], pos[B][1] - (W / 2.0 + 0.35), "B",
            ha="center", va="top", fontsize=9, fontweight="bold",
            color="#9b59b6")

    ax.set_xlim(-0.5, 4.5)
    ax.set_ylim(-(W / 2.0 + 0.8), (W / 2.0 + 0.5))
    _finish(ax, cmap, norm, cbar_label, title)


# ---------------------------------------------------------------------------
# Parallel (K disjoint paths of length L)
# ---------------------------------------------------------------------------

def draw_parallel(ax, edge_list, edge_vals, learned_edges, true_opt_edges,
                  K=4, L=6, title="", cbar_label="$q_e$"):
    """edge_list elements are (u, v) where u, v are node names like "S", "T",
    or "N(k,d)" (as built by parallel/bandit_parallel.make_parallel)."""
    learned_set = set(learned_edges) if learned_edges else set()
    opt_set = set(true_opt_edges) if true_opt_edges else set()

    def node_pos(node):
        if node == "S": return (0, 0)
        if node == "T": return (L, 0)
        # "N(k,d)"
        inside = node[2:-1]  # strip "N(" and ")"
        k_s, d_s = inside.split(",")
        k, d = int(k_s), int(d_s)
        y = (k - (K - 1) / 2.0) * 1.0
        return (d, y)

    cmap = plt.cm.RdYlGn
    vmin, vmax = _norm_vals(edge_vals, edge_list)
    norm = Normalize(vmin=vmin, vmax=vmax)

    nodes = set()
    for (u, v) in edge_list:
        nodes.add(u); nodes.add(v)
        val = _edge_val(edge_vals, (u, v), edge_list)
        _draw_edge(ax, node_pos(u), node_pos(v), val, norm, cmap,
                   (u, v) in learned_set, (u, v) in opt_set,
                   show_label=(K <= 8))

    for node in nodes:
        x, y = node_pos(node)
        col = "#2ecc71" if node == "S" else \
              "#e74c3c" if node == "T" else "steelblue"
        ax.plot(x, y, "o", color=col, ms=7, zorder=6)

    ax.set_xlim(-0.5, L + 0.5)
    margin = max(1.0, K / 2.0)
    ax.set_ylim(-margin, margin)
    _finish(ax, cmap, norm, cbar_label, title)


# ---------------------------------------------------------------------------
# Shuffled (layered fully-connected: S, (L-1) layers of K nodes, T)
# ---------------------------------------------------------------------------

def draw_shuffled(ax, edge_list, edge_vals, learned_edges, true_opt_edges,
                  K=3, L=4, title="", cbar_label="$q_e$"):
    """Node names: "S", "T", or tuple (d, i) for d in 1..L-1, i in 0..K-1."""
    learned_set = set(learned_edges) if learned_edges else set()
    opt_set = set(true_opt_edges) if true_opt_edges else set()

    def node_pos(node):
        if node == "S": return (0, 0)
        if node == "T": return (L, 0)
        d, i = node
        y = (i - (K - 1) / 2.0) * 1.0
        return (d, y)

    cmap = plt.cm.RdYlGn
    vmin, vmax = _norm_vals(edge_vals, edge_list)
    norm = Normalize(vmin=vmin, vmax=vmax)

    nodes = set()
    show_lbl = (K <= 3 and L <= 5)
    for (u, v) in edge_list:
        nodes.add(u); nodes.add(v)
        val = _edge_val(edge_vals, (u, v), edge_list)
        _draw_edge(ax, node_pos(u), node_pos(v), val, norm, cmap,
                   (u, v) in learned_set, (u, v) in opt_set,
                   show_label=show_lbl)

    for node in nodes:
        x, y = node_pos(node)
        col = "#2ecc71" if node == "S" else \
              "#e74c3c" if node == "T" else "steelblue"
        ax.plot(x, y, "o", color=col, ms=6, zorder=6)

    ax.set_xlim(-0.5, L + 0.5)
    margin = max(1.0, K / 2.0)
    ax.set_ylim(-margin, margin)
    _finish(ax, cmap, norm, cbar_label, title)
