"""Per-account graph and behavioural features (no neural networks)."""
from __future__ import annotations

from collections import defaultdict

import networkx as nx
import numpy as np
import pandas as pd

from .config import IDENTIFIER_TYPES, PipelineConfig
from .graph import GraphBundle

FAST_FORWARD_HOURS = 6.0


def cycle_membership(transfers: nx.DiGraph, max_len: int) -> tuple[dict, dict, list]:
    """Count directed simple cycles per node.

    Returns (long_cycles, reciprocal, cycles) where ``long_cycles`` counts cycles of
    length 3..max_len and ``reciprocal`` counts 2-cycles (A->B->A, which are common
    and mostly benign: friends paying each other back).
    """
    long_c: dict = defaultdict(int)
    recip: dict = defaultdict(int)
    cycles: list = []
    for cyc in nx.simple_cycles(transfers, length_bound=max_len):
        if len(cyc) == 2:
            for n in cyc:
                recip[n] += 1
        elif len(cyc) >= 3:
            cycles.append(list(cyc))
            for n in cyc:
                long_c[n] += 1
    return dict(long_c), dict(recip), cycles


def fast_forward_fraction(times_in: np.ndarray, times_out: np.ndarray, hours: float = FAST_FORWARD_HOURS) -> float:
    """Fraction of incoming transfers followed by an outgoing transfer within ``hours``."""
    if len(times_in) == 0 or len(times_out) == 0:
        return 0.0
    times_out = np.sort(times_out)
    window = hours / 24.0
    idx = np.searchsorted(times_out, times_in, side="left")
    hit = 0
    for t, i in zip(times_in, idx):
        if i < len(times_out) and times_out[i] - t <= window:
            hit += 1
    return hit / len(times_in)


def max_in_window(times: np.ndarray, window_days: float, weights: np.ndarray | None = None) -> float:
    """Maximum count (or weight sum) of events inside any sliding window."""
    if len(times) == 0:
        return 0.0
    order = np.argsort(times)
    t = np.asarray(times)[order]
    w = np.ones_like(t) if weights is None else np.asarray(weights, dtype=float)[order]
    csum = np.concatenate([[0.0], np.cumsum(w)])
    j = np.searchsorted(t, t + window_days, side="right")
    return float(np.max(csum[j] - csum[np.arange(len(t))]))


def max_gap_days(times: np.ndarray) -> float:
    if len(times) < 2:
        return 0.0
    t = np.sort(times)
    return float(np.max(np.diff(t)))


FEATURE_COLUMNS = [
    "id_degree", "n_shared_total", "multi_type_neighbors", "max_value_degree",
    *[f"share_{t}" for t in IDENTIFIER_TYPES],
    "nbr_signup_within_7d", "nbr_signup_spread_days",
    "tx_in_count", "tx_out_count", "amt_in", "amt_out", "uniq_counterparties",
    "pagerank", "passthrough_ratio", "fast_forward_frac",
    "max_out_24h", "max_in_24h", "burst_out_share_48h", "max_gap_days",
    "triangles", "clustering", "cycles_long", "cycles_reciprocal",
    "comm_size", "comm_identity_density", "comm_cycle_frac",
]


def compute_features(accounts: pd.DataFrame, transfers: pd.DataFrame, graphs: GraphBundle,
                     communities: dict, cfg: PipelineConfig | None = None) -> tuple[pd.DataFrame, list]:
    """Return (features indexed by account_id, list of detected long cycles)."""
    cfg = cfg or PipelineConfig()
    ids = list(accounts["account_id"])
    ident, txg, comb = graphs.identity, graphs.transfers, graphs.combined
    signup = dict(zip(accounts["account_id"], (accounts["signup_ts"] - accounts["signup_ts"].min()).dt.total_seconds() / 86400))

    f = pd.DataFrame(index=pd.Index(ids, name="account_id"))

    # ---- identity / entity-resolution features
    rows = []
    for a in ids:
        nbrs = list(ident.neighbors(a))
        type_counts = {t: 0 for t in IDENTIFIER_TYPES}
        n_shared = 0
        multi = 0
        for b in nbrs:
            d = ident[a][b]
            n_shared += d["n_shared"]
            if len(d["shared"]) >= 2:
                multi += 1
            for t in d["shared"]:
                type_counts[t] += 1
        sig = [signup[b] for b in nbrs]
        within7 = sum(1 for s in sig if abs(s - signup[a]) <= 7)
        spread = float(np.std(sig + [signup[a]])) if sig else 365.0
        rows.append([len(nbrs), n_shared, multi, *[type_counts[t] for t in IDENTIFIER_TYPES], within7, spread])
    cols = ["id_degree", "n_shared_total", "multi_type_neighbors", *[f"share_{t}" for t in IDENTIFIER_TYPES],
            "nbr_signup_within_7d", "nbr_signup_spread_days"]
    f[cols] = np.array(rows, dtype=float)

    # max accounts per identifier value (post pruning) touching this account
    mvd: dict = defaultdict(int)
    for a, b, d in ident.edges(data=True):
        for t, vals in d["shared"].items():
            for v in vals:
                k = graphs.value_degree.get((t, v), 0)
                mvd[a] = max(mvd[a], k)
                mvd[b] = max(mvd[b], k)
    f["max_value_degree"] = [float(mvd.get(a, 1 if ident.degree(a) == 0 else 0)) for a in ids]

    # ---- transfer / velocity features
    tx = transfers.copy()
    t0 = accounts["signup_ts"].min()
    tx["day"] = (tx["ts"] - t0).dt.total_seconds() / 86400
    out_g = {k: v for k, v in tx.groupby("src")}
    in_g = {k: v for k, v in tx.groupby("dst")}
    empty = tx.iloc[0:0]
    rows = []
    for a in ids:
        o = out_g.get(a, empty)
        i = in_g.get(a, empty)
        amt_in, amt_out = float(i["amount"].sum()), float(o["amount"].sum())
        uniq = len(set(o["dst"]).union(set(i["src"])))
        passthrough = min(amt_out / amt_in, 5.0) if amt_in > 0 else 0.0
        ff = fast_forward_fraction(i["day"].to_numpy(), o["day"].to_numpy())
        mo24 = max_in_window(o["day"].to_numpy(), 1.0)
        mi24 = max_in_window(i["day"].to_numpy(), 1.0)
        burst = (max_in_window(o["day"].to_numpy(), 2.0, o["amount"].to_numpy()) / amt_out) if amt_out > 0 else 0.0
        gap = max_gap_days(np.concatenate([o["day"].to_numpy(), i["day"].to_numpy()]))
        rows.append([len(i), len(o), amt_in, amt_out, uniq, passthrough, ff, mo24, mi24, burst, gap])
    cols = ["tx_in_count", "tx_out_count", "amt_in", "amt_out", "uniq_counterparties", "passthrough_ratio",
            "fast_forward_frac", "max_out_24h", "max_in_24h", "burst_out_share_48h", "max_gap_days"]
    f[cols] = np.array(rows, dtype=float)

    pr = nx.pagerank(txg, weight="amount", alpha=0.85) if txg.number_of_edges() else {a: 0.0 for a in ids}
    f["pagerank"] = [pr.get(a, 0.0) * len(ids) for a in ids]  # scaled so mean ~ 1

    # ---- structural features on the combined graph
    simple = nx.Graph(comb.edges())
    simple.add_nodes_from(ids)
    tri = nx.triangles(simple)
    clu = nx.clustering(simple)
    f["triangles"] = [float(tri[a]) for a in ids]
    f["clustering"] = [float(clu[a]) for a in ids]

    long_c, recip, cycles = cycle_membership(txg, cfg.cycle_max_len)
    f["cycles_long"] = [float(long_c.get(a, 0)) for a in ids]
    f["cycles_reciprocal"] = [float(recip.get(a, 0)) for a in ids]

    # ---- community context features
    comm_members: dict = defaultdict(list)
    for a in ids:
        comm_members[communities[a]].append(a)
    comm_stats = {}
    for c, mem in comm_members.items():
        n = len(mem)
        sub_e = ident.subgraph(mem).number_of_edges()
        dens = (2 * sub_e / (n * (n - 1))) if n > 1 else 0.0
        cyc_frac = sum(1 for m in mem if long_c.get(m, 0) > 0) / n
        comm_stats[c] = (n, dens, cyc_frac)
    f["comm_size"] = [float(comm_stats[communities[a]][0]) for a in ids]
    f["comm_identity_density"] = [comm_stats[communities[a]][1] for a in ids]
    f["comm_cycle_frac"] = [comm_stats[communities[a]][2] for a in ids]

    return f[FEATURE_COLUMNS].astype(float), cycles
