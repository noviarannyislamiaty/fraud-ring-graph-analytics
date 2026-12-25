import networkx as nx
import pandas as pd
import pytest

from fraudring.config import PipelineConfig
from fraudring.graph import (build_combined_graph, build_graphs, build_identity_graph, build_transfer_graph,
                             identity_components, louvain_communities, prune_hub_identifiers, split_groups)


def _acc(ids):
    return pd.DataFrame({"account_id": ids})


def _ids(rows):
    return pd.DataFrame(rows, columns=["account_id", "id_type", "value"])


def test_prune_removes_hubs():
    rows = [(f"A{i}", "ip", "hub") for i in range(5)] + [("A0", "device", "d1"), ("A1", "device", "d1")]
    kept, hubs = prune_hub_identifiers(_ids(rows), max_accounts=3)
    assert hubs == {("ip", "hub")}
    assert set(kept["value"]) == {"d1"}


@pytest.mark.parametrize("n,limit,pruned", [(3, 3, False), (4, 3, True), (2, 1, True), (12, 12, False)])
def test_prune_threshold_boundary(n, limit, pruned):
    rows = [(f"A{i}", "ip", "x") for i in range(n)]
    _, hubs = prune_hub_identifiers(_ids(rows), max_accounts=limit)
    assert (("ip", "x") in hubs) == pruned


def test_prune_no_hubs_returns_copy():
    df = _ids([("A0", "ip", "x")])
    kept, hubs = prune_hub_identifiers(df, 5)
    assert hubs == set() and kept is not df and len(kept) == 1


def test_identity_graph_edges_and_attributes():
    g, vdeg = build_identity_graph(_acc(["A", "B", "C"]),
                                   _ids([("A", "device", "d"), ("B", "device", "d"), ("A", "phone", "p"),
                                         ("B", "phone", "p"), ("C", "phone", "q")]))
    assert g.has_edge("A", "B") and not g.has_edge("A", "C")
    assert g["A"]["B"]["n_shared"] == 2
    assert set(g["A"]["B"]["shared"]) == {"device", "phone"}
    assert vdeg[("device", "d")] == 2 and vdeg[("phone", "q")] == 1
    assert "C" in g.nodes


def test_identity_graph_clique_for_shared_value():
    g, _ = build_identity_graph(_acc(list("ABCD")), _ids([(x, "address", "a1") for x in "ABCD"]))
    assert g.number_of_edges() == 6


def test_identity_graph_duplicate_links_counted_once():
    g, _ = build_identity_graph(_acc(["A", "B"]), _ids([("A", "card", "c"), ("A", "card", "c"), ("B", "card", "c")]))
    assert g["A"]["B"]["n_shared"] == 1


def test_transfer_graph_aggregates():
    tx = pd.DataFrame({"src": ["A", "A", "B"], "dst": ["B", "B", "A"], "amount": [10.0, 5.0, 3.0]})
    g = build_transfer_graph(_acc(["A", "B", "C"]), tx)
    assert g["A"]["B"]["count"] == 2 and g["A"]["B"]["amount"] == 15.0
    assert g["B"]["A"]["count"] == 1
    assert g.number_of_nodes() == 3


def test_transfer_graph_empty():
    g = build_transfer_graph(_acc(["A"]), pd.DataFrame(columns=["src", "dst", "amount"]))
    assert g.number_of_edges() == 0


def test_combined_graph_weights():
    cfg = PipelineConfig(identity_edge_weight=3.0, transfer_edge_weight=1.0)
    ident = nx.Graph()
    ident.add_edge("A", "B", n_shared=2, shared={})
    tx = nx.DiGraph()
    tx.add_edge("A", "B", count=2, amount=1.0)
    tx.add_edge("B", "A", count=1, amount=1.0)
    tx.add_edge("B", "C", count=4, amount=1.0)
    g = build_combined_graph(ident, tx, cfg)
    assert g["A"]["B"]["weight"] == pytest.approx(3 * 2 + 2 + 1)
    assert g["B"]["C"]["weight"] == pytest.approx(4)


def test_build_graphs_bundle(data, pcfg):
    b = build_graphs(data.accounts, data.identifiers, data.transfers, pcfg)
    n = len(data.accounts)
    assert b.identity.number_of_nodes() == n
    assert b.transfers.number_of_nodes() == n
    assert b.combined.number_of_nodes() == n
    assert len(b.pruned_values) > 0
    assert max(b.value_degree.values()) <= pcfg.hub_max_accounts


def test_identity_components_partition():
    g = nx.Graph([("A", "B"), ("C", "D"), ("D", "E")])
    g.add_node("F")
    comp = identity_components(g)
    assert comp["A"] == comp["B"] and comp["C"] == comp["E"] and comp["A"] != comp["C"]
    assert comp["C"] == "K00001"  # largest first
    assert len(set(comp.values())) == 3


def test_louvain_separates_two_cliques():
    g = nx.Graph()
    for grp in ("abcde", "vwxyz"):
        for i in grp:
            for j in grp:
                if i < j:
                    g.add_edge(i, j, weight=5.0)
    g.add_edge("a", "v", weight=0.1)
    comm = louvain_communities(g, PipelineConfig(seed=1))
    assert len({comm[x] for x in "abcde"}) == 1
    assert comm["a"] != comm["v"]


def test_louvain_deterministic(result, pcfg):
    again = louvain_communities(result.graphs.combined, pcfg)
    assert again == result.communities


def test_split_groups_join():
    p1 = {"a": 1, "b": 1, "c": 2, "d": 3}
    p2 = {"a": "x", "b": "y", "c": "y", "d": "z"}
    g = split_groups(p1, p2)
    assert g["a"] == g["b"] == g["c"]
    assert g["d"] != g["a"]


def test_split_groups_single_partition_identity():
    p = {"a": 1, "b": 2, "c": 2}
    g = split_groups(p)
    assert g["b"] == g["c"] and g["a"] != g["b"]


def test_groups_refine_neither_partition(result):
    # each community and each identity component lies within a single split group
    for part in (result.communities, result.components):
        inv = {}
        for n, lab in part.items():
            inv.setdefault(lab, set()).add(result.groups[n])
        assert all(len(v) == 1 for v in inv.values())


def test_rings_mostly_inside_single_community(result):
    acc = result.data.accounts
    fr = acc[acc["ring_id"] != ""]
    purity = fr.groupby("ring_id")["account_id"].apply(
        lambda m: pd.Series([result.communities[x] for x in m]).value_counts(normalize=True).iloc[0])
    assert purity.mean() >= 0.9
