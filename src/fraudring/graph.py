"""Graph construction: entity-resolution graph, transfer graph, communities."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from itertools import combinations

import networkx as nx
import numpy as np
import pandas as pd

from .config import PipelineConfig


@dataclass
class GraphBundle:
    identity: nx.Graph  # account -- account, edge attr: shared {type: [values]}, n_shared
    transfers: nx.DiGraph  # src -> dst, edge attr: count, amount
    combined: nx.Graph  # weighted union used for Louvain
    pruned_values: set = field(default_factory=set)
    value_degree: dict = field(default_factory=dict)  # (type, value) -> n accounts (after pruning)


def prune_hub_identifiers(identifiers: pd.DataFrame, max_accounts: int) -> tuple[pd.DataFrame, set]:
    """Drop identifier values linked to more than ``max_accounts`` accounts.

    Public IPs, shared office devices and similar hubs connect unrelated people and
    would glue the whole graph into one component.
    """
    counts = identifiers.groupby(["id_type", "value"])["account_id"].nunique()
    hubs = set(counts[counts > max_accounts].index)
    if not hubs:
        return identifiers.copy(), set()
    keys = list(zip(identifiers["id_type"], identifiers["value"]))
    mask = np.array([k not in hubs for k in keys], dtype=bool)
    return identifiers[mask].copy(), hubs


def build_identity_graph(accounts: pd.DataFrame, identifiers: pd.DataFrame) -> tuple[nx.Graph, dict]:
    g = nx.Graph()
    g.add_nodes_from(accounts["account_id"])
    by_value: dict = defaultdict(list)
    for aid, t, v in identifiers[["account_id", "id_type", "value"]].itertuples(index=False):
        by_value[(t, v)].append(aid)
    value_degree = {}
    for (t, v), members in by_value.items():
        members = sorted(set(members))
        value_degree[(t, v)] = len(members)
        for a, b in combinations(members, 2):
            if g.has_edge(a, b):
                d = g[a][b]
            else:
                g.add_edge(a, b, shared={}, n_shared=0)
                d = g[a][b]
            d["shared"].setdefault(t, []).append(v)
            d["n_shared"] += 1
    return g, value_degree


def build_transfer_graph(accounts: pd.DataFrame, transfers: pd.DataFrame) -> nx.DiGraph:
    g = nx.DiGraph()
    g.add_nodes_from(accounts["account_id"])
    if len(transfers):
        agg = transfers.groupby(["src", "dst"]).agg(count=("amount", "size"), amount=("amount", "sum")).reset_index()
        for s, d, c, a in agg.itertuples(index=False):
            g.add_edge(s, d, count=int(c), amount=float(a))
    return g


def build_combined_graph(identity: nx.Graph, transfers: nx.DiGraph, cfg: PipelineConfig) -> nx.Graph:
    g = nx.Graph()
    g.add_nodes_from(identity.nodes())
    for a, b, d in identity.edges(data=True):
        g.add_edge(a, b, weight=cfg.identity_edge_weight * d["n_shared"])
    for s, t, d in transfers.edges(data=True):
        w = cfg.transfer_edge_weight * d["count"]
        if g.has_edge(s, t):
            g[s][t]["weight"] += w
        else:
            g.add_edge(s, t, weight=w)
    return g


def build_graphs(accounts: pd.DataFrame, identifiers: pd.DataFrame, transfers: pd.DataFrame,
                 cfg: PipelineConfig | None = None) -> GraphBundle:
    cfg = cfg or PipelineConfig()
    pruned_ids, hubs = prune_hub_identifiers(identifiers, cfg.hub_max_accounts)
    ident, vdeg = build_identity_graph(accounts, pruned_ids)
    tx = build_transfer_graph(accounts, transfers)
    comb = build_combined_graph(ident, tx, cfg)
    return GraphBundle(ident, tx, comb, hubs, vdeg)


# ----------------------------------------------------------------- partitions
def _label(partition: list[set], prefix: str) -> dict:
    """Stable labelling: largest first, ties broken by smallest member id."""
    ordered = sorted(partition, key=lambda c: (-len(c), min(c)))
    return {n: f"{prefix}{i + 1:05d}" for i, comm in enumerate(ordered) for n in comm}


def identity_components(identity: nx.Graph) -> dict:
    return _label([set(c) for c in nx.connected_components(identity)], "K")


def louvain_communities(combined: nx.Graph, cfg: PipelineConfig) -> dict:
    comms = nx.community.louvain_communities(
        combined, weight="weight", resolution=cfg.louvain_resolution, seed=cfg.seed
    )
    return _label([set(c) for c in comms], "C")


def split_groups(*partitions: dict) -> dict:
    """Join of several partitions (union-find): two accounts are in the same group if
    any partition puts them together. Used for the leakage-safe train/test split."""
    parent: dict = {}

    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)

    for part in partitions:
        first: dict = {}
        for node, lab in part.items():
            find(node)
            if lab in first:
                union(first[lab], node)
            else:
                first[lab] = node
    roots = defaultdict(set)
    for n in parent:
        roots[find(n)].add(n)
    return _label(list(roots.values()), "G")
