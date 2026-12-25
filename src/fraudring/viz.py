"""Static PNG charts (matplotlib, Agg backend)."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import networkx as nx  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from sklearn.inspection import permutation_importance  # noqa: E402
from sklearn.metrics import average_precision_score, precision_recall_curve  # noqa: E402

BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": "#bbbbbb", "axes.labelcolor": TEXT, "xtick.color": TEXT2,
    "ytick.color": TEXT2, "axes.spines.top": False, "axes.spines.right": False, "axes.titleweight": "bold",
    "axes.titlesize": 11, "figure.dpi": 110,
})


def plot_pr_curves(result, path) -> dict:
    sc = result.scores
    acc = result.data.accounts.set_index("account_id")
    te = sc[sc["split"] == "test"]
    y = acc.loc[te.index, "is_fraud"].to_numpy()
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
    series = [("hgb", "Gradient boosting (graph features)", BLUE, "-"),
              ("hybrid", "Hybrid (0.6 model + 0.4 rules)", ORANGE, "--"),
              ("logreg", "Logistic regression", AQUA, "-."),
              ("rule", "Rules only", YELLOW, ":")]
    aps = {}
    ax = axes[0]
    for key, label, color, ls in series:
        p, r, _ = precision_recall_curve(y, te[key])
        ap = average_precision_score(y, te[key])
        aps[key] = float(ap)
        ax.plot(r, p, color=color, lw=2, ls=ls, label=f"{label}  AP={ap:.3f}")
    base = y.mean()
    ax.axhline(base, color=TEXT2, lw=1, ls=(0, (2, 3)))
    ax.text(0.55, base + 0.02, f"base rate {base:.3f}", color=TEXT2, fontsize=8)
    ax.set(xlabel="Recall", ylabel="Precision", xlim=(0, 1.01), ylim=(0, 1.03),
           title=f"Account level - held-out test split (n={len(y)}, fraud={int(y.sum())})")
    ax.grid(color=GRID, lw=0.8)
    ax.legend(loc="lower left", bbox_to_anchor=(0.0, 0.15), fontsize=8, frameon=True, facecolor="white",
              edgecolor="none", framealpha=0.95)

    ax = axes[1]
    test_ids = set(te.index)
    c = result.candidates
    c = c[[set(m) <= test_ids for m in c["members"]]]
    if len(c) and c["is_true_ring"].nunique() == 2:
        p, r, _ = precision_recall_curve(c["is_true_ring"], c["ring_score"])
        ap = average_precision_score(c["is_true_ring"], c["ring_score"])
        aps["ring"] = float(ap)
        ax.step(r, p, where="post", color=BLUE, lw=2, label=f"Ring candidates  AP={ap:.3f}")
    ax.set(xlabel="Recall (ring candidates)", ylabel="Precision", xlim=(0, 1.01), ylim=(0, 1.03),
           title=f"Ring level - test candidates (n={len(c)}, true rings={int(c['is_true_ring'].sum()) if len(c) else 0})")
    ax.grid(color=GRID, lw=0.8)
    ax.legend(loc="lower left", fontsize=8, frameon=False)
    fig.suptitle("Paloma Pay (fictional) - fraud ring detection, precision-recall", x=0.01, ha="left",
                 fontweight="bold", color=TEXT)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return aps


def _ring_subgraph(result, members: list[str], max_neighbors: int = 14) -> nx.Graph:
    comb, ident, tx = result.graphs.combined, result.graphs.identity, result.graphs.transfers
    mset = set(members)
    nbrs: dict = {}
    for m in members:
        for n in comb.neighbors(m):
            if n not in mset:
                nbrs[n] = nbrs.get(n, 0) + comb[m][n]["weight"]
    keep_n = [n for n, _ in sorted(nbrs.items(), key=lambda kv: (-kv[1], kv[0]))[:max_neighbors]]
    nodes = list(members) + keep_n
    g = nx.Graph()
    g.add_nodes_from(nodes)
    for a in nodes:
        for b in nodes:
            if a < b:
                if ident.has_edge(a, b):
                    g.add_edge(a, b, kind="identity")
                elif tx.has_edge(a, b) or tx.has_edge(b, a):
                    g.add_edge(a, b, kind="transfer")
    return g


PATTERN_RULES = ["SHARED_DEVICE", "RAPID_PASS_THROUGH", "CIRCULAR_FLOW", "BUST_OUT"]


def select_diverse_rings(result, n: int = 4) -> pd.DataFrame:
    """Highest-scoring flagged ring per dominant behaviour pattern (by rule hits, no ground truth),
    topped up with the next best rings when a pattern has no flagged ring."""
    flagged = result.candidates[result.candidates["ring_score"] >= result.model.threshold]
    chosen: list[str] = []
    for code in PATTERN_RULES:
        best = None
        for _, r in flagged.iterrows():
            if r["ring_key"] in chosen:
                continue
            hits = result.fired.loc[r["members"]].mean()
            if hits.idxmax() == code and hits.max() >= 0.5:
                best = r["ring_key"]
                break
        if best:
            chosen.append(best)
    for k in flagged["ring_key"]:
        if len(chosen) >= n:
            break
        if k not in chosen:
            chosen.append(k)
    return flagged.set_index("ring_key").loc[chosen[:n]].reset_index()


def plot_top_rings(result, path, n: int = 4) -> list[str]:
    flagged = select_diverse_rings(result, n)
    acc = result.data.accounts.set_index("account_id")
    cols = 2
    rows = int(np.ceil(max(len(flagged), 1) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(11, 5.2 * rows))
    axes = np.atleast_1d(axes).ravel()
    keys = []
    for ax, (_, ring) in zip(axes, flagged.iterrows()):
        keys.append(ring["ring_key"])
        members = list(ring["members"])
        g = _ring_subgraph(result, members)
        pos = nx.spring_layout(g, seed=7, k=0.9 / np.sqrt(max(g.number_of_nodes(), 1)))
        ide = [(a, b) for a, b, d in g.edges(data=True) if d["kind"] == "identity"]
        trf = [(a, b) for a, b, d in g.edges(data=True) if d["kind"] == "transfer"]
        nx.draw_networkx_edges(g, pos, edgelist=trf, ax=ax, edge_color="#9a9a9a", width=1.2)
        nx.draw_networkx_edges(g, pos, edgelist=ide, ax=ax, edge_color=ORANGE, width=2.2, style="dashed")
        mem = [n for n in g if n in set(members)]
        oth = [n for n in g if n not in set(members)]
        for nodes, color, size in ((oth, BLUE, 140), (mem, ORANGE, 330)):
            tri = [n for n in nodes if acc.loc[n, "is_fraud"] == 1]
            cir = [n for n in nodes if acc.loc[n, "is_fraud"] == 0]
            nx.draw_networkx_nodes(g, pos, nodelist=cir, node_color=color, node_size=size, ax=ax,
                                   node_shape="o", edgecolors="white", linewidths=1.5)
            nx.draw_networkx_nodes(g, pos, nodelist=tri, node_color=color, node_size=size * 1.2, ax=ax,
                                   node_shape="^", edgecolors="white", linewidths=1.5)
        nx.draw_networkx_labels(g, pos, labels={n: n[-3:] for n in mem}, font_size=7, ax=ax, font_color=TEXT)
        truth = ring.get("dominant_true_ring", "")
        rtype = acc.loc[acc["ring_id"] == truth, "ring_type"].iloc[0] if truth else "n/a"
        ax.set_title(f"{ring['ring_key']}  |  score {ring['ring_score']:.2f}  |  {len(members)} members\n"
                     f"ground truth: {truth or 'none'} ({rtype}), fraud share {ring['fraud_frac']:.0%}",
                     fontsize=9.5)
        ax.axis("off")
    for ax in axes[len(flagged):]:
        ax.axis("off")
    handles = [
        Line2D([], [], marker="o", ls="", color=ORANGE, markersize=10, label="flagged ring member"),
        Line2D([], [], marker="o", ls="", color=BLUE, markersize=8, label="1-hop neighbour (not flagged)"),
        Line2D([], [], marker="^", ls="", color="#555555", markersize=9, label="ground-truth fraud (triangle)"),
        Line2D([], [], color=ORANGE, lw=2.2, ls="--", label="shared identifier link"),
        Line2D([], [], color="#9a9a9a", lw=1.2, label="money transfer link"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=5, frameon=False, fontsize=8.5)
    fig.suptitle("Flagged rings, one per dominant pattern - investigator view (labels = last 3 digits of account ID)",
                 x=0.01, ha="left", fontweight="bold", color=TEXT)
    fig.tight_layout(rect=(0, 0.04, 1, 0.97))
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return keys


def plot_feature_importance(result, path, top: int = 12) -> pd.DataFrame:
    sc = result.scores
    te = sc.index[sc["split"] == "test"]
    X = result.features.loc[te, result.model.feature_columns]
    y = result.data.accounts.set_index("account_id").loc[te, "is_fraud"]
    pi = permutation_importance(result.model.final_models["hgb"], X, y, scoring="average_precision",
                                n_repeats=5, random_state=result.cfg.seed)
    imp = pd.DataFrame({"feature": X.columns, "importance": pi.importances_mean, "std": pi.importances_std})
    imp = imp.sort_values("importance", ascending=False).reset_index(drop=True)
    show = imp.head(top).iloc[::-1]
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh(show["feature"], show["importance"], color=BLUE, height=0.6)
    for yv, (v, s) in enumerate(zip(show["importance"], show["std"])):
        ax.text(v + 0.002, yv, f"{v:.3f}", va="center", fontsize=8, color=TEXT)
    ax.set(xlabel="Drop in PR-AUC when feature is shuffled (test split, 5 repeats)",
           title="Which graph features drive the model (permutation importance)")
    ax.grid(axis="x", color=GRID, lw=0.8)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return imp
