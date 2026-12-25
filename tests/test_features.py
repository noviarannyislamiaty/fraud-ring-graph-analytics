import networkx as nx
import numpy as np
import pandas as pd
import pytest

from fraudring.config import PipelineConfig
from fraudring.features import (FEATURE_COLUMNS, compute_features, cycle_membership, fast_forward_fraction,
                                max_gap_days, max_in_window)
from fraudring.graph import build_graphs, louvain_communities

T0 = pd.Timestamp("2026-06-01")


def tiny():
    accounts = pd.DataFrame({
        "account_id": ["A", "B", "C", "D", "E", "F"],
        "signup_ts": [T0, T0 + pd.Timedelta(days=1), T0 + pd.Timedelta(days=2), T0 + pd.Timedelta(days=100),
                      T0, T0 + pd.Timedelta(days=50)],
    })
    ids = pd.DataFrame([
        ("A", "device", "d1"), ("B", "device", "d1"), ("C", "device", "d1"),
        ("A", "phone", "p1"), ("B", "phone", "p1"),
        ("D", "device", "d4"), ("E", "device", "d5"), ("F", "device", "d6"),
        ("E", "card", "c1"), ("F", "card", "c1"),
    ], columns=["account_id", "id_type", "value"])
    h = lambda d: T0 + pd.Timedelta(days=d)  # noqa: E731
    tx = pd.DataFrame([
        ("D", "E", 100.0, h(10.0)),
        ("E", "F", 95.0, h(10.1)),   # E forwards within 2.4h
        ("F", "D", 90.0, h(10.2)),   # closes 3-cycle D->E->F->D
        ("A", "B", 20.0, h(20.0)),
        ("B", "A", 20.0, h(21.0)),   # reciprocal pair
        ("C", "D", 5.0, h(1.0)),
        ("C", "D", 500.0, h(60.0)),  # dormant 59 days then burst
    ], columns=["src", "dst", "amount", "ts"])
    return accounts, ids, tx


@pytest.fixture(scope="module")
def tiny_feats():
    acc, ids, tx = tiny()
    cfg = PipelineConfig(seed=1)
    g = build_graphs(acc, ids, tx, cfg)
    comm = louvain_communities(g.combined, cfg)
    f, cycles = compute_features(acc, tx, g, comm, cfg)
    return f, cycles, comm


def test_feature_columns_complete(tiny_feats):
    f, _, _ = tiny_feats
    assert list(f.columns) == FEATURE_COLUMNS
    assert not f.isna().any().any()


@pytest.mark.parametrize("acc,expected", [("A", 2), ("B", 2), ("C", 2), ("D", 0), ("E", 1), ("F", 1)])
def test_id_degree(tiny_feats, acc, expected):
    assert tiny_feats[0].loc[acc, "id_degree"] == expected


@pytest.mark.parametrize("acc,col,expected", [
    ("A", "share_device", 2), ("A", "share_phone", 1), ("C", "share_phone", 0),
    ("E", "share_card", 1), ("D", "share_card", 0), ("A", "multi_type_neighbors", 1),
    ("C", "multi_type_neighbors", 0), ("A", "n_shared_total", 3),
])
def test_identifier_sharing(tiny_feats, acc, col, expected):
    assert tiny_feats[0].loc[acc, col] == expected


def test_max_value_degree(tiny_feats):
    f = tiny_feats[0]
    assert f.loc["A", "max_value_degree"] == 3
    assert f.loc["E", "max_value_degree"] == 2


def test_signup_within_7d(tiny_feats):
    f = tiny_feats[0]
    assert f.loc["A", "nbr_signup_within_7d"] == 2
    assert f.loc["E", "nbr_signup_within_7d"] == 0  # F opened 50 days later


def test_signup_spread_default_for_isolated(tiny_feats):
    assert tiny_feats[0].loc["D", "nbr_signup_spread_days"] == 365.0


@pytest.mark.parametrize("acc,tin,tout", [("D", 3, 1), ("E", 1, 1), ("C", 0, 2), ("A", 1, 1)])
def test_tx_counts(tiny_feats, acc, tin, tout):
    f = tiny_feats[0]
    assert f.loc[acc, "tx_in_count"] == tin and f.loc[acc, "tx_out_count"] == tout


def test_amounts(tiny_feats):
    f = tiny_feats[0]
    assert f.loc["D", "amt_in"] == pytest.approx(595.0)
    assert f.loc["C", "amt_out"] == pytest.approx(505.0)


def test_passthrough_ratio(tiny_feats):
    f = tiny_feats[0]
    assert f.loc["E", "passthrough_ratio"] == pytest.approx(0.95)
    assert f.loc["C", "passthrough_ratio"] == 0.0  # no inflow


def test_fast_forward_flags_mule_like_account(tiny_feats):
    f = tiny_feats[0]
    assert f.loc["E", "fast_forward_frac"] == 1.0
    assert f.loc["A", "fast_forward_frac"] == 0.0  # waited 1 day


def test_cycles(tiny_feats):
    f, cycles, _ = tiny_feats
    assert f.loc["D", "cycles_long"] == 1 and f.loc["E", "cycles_long"] == 1
    assert f.loc["A", "cycles_long"] == 0
    assert f.loc["A", "cycles_reciprocal"] == 1
    assert any(set(c) == {"D", "E", "F"} for c in cycles)


def test_bust_out_features(tiny_feats):
    f = tiny_feats[0]
    assert f.loc["C", "max_gap_days"] == pytest.approx(59.0)
    assert f.loc["C", "burst_out_share_48h"] == pytest.approx(500 / 505)


def test_triangles_abc(tiny_feats):
    f = tiny_feats[0]
    assert f.loc["A", "triangles"] >= 1 and f.loc["A", "clustering"] > 0


def test_pagerank_scaled_mean_one(tiny_feats):
    assert tiny_feats[0]["pagerank"].mean() == pytest.approx(1.0, rel=1e-6)


def test_comm_features_in_range(tiny_feats):
    f = tiny_feats[0]
    assert (f["comm_identity_density"].between(0, 1)).all()
    assert (f["comm_cycle_frac"].between(0, 1)).all()
    assert (f["comm_size"] >= 1).all()


# ------------------------------------------------------------------ helpers
@pytest.mark.parametrize("tin,tout,expected", [
    ([0.0], [0.1], 1.0), ([0.0], [0.5], 0.0), ([0.0, 1.0], [1.1], 0.5), ([], [1.0], 0.0), ([1.0], [], 0.0),
    ([1.0], [0.5], 0.0),
])
def test_fast_forward_fraction(tin, tout, expected):
    assert fast_forward_fraction(np.array(tin), np.array(tout)) == pytest.approx(expected)


@pytest.mark.parametrize("times,window,expected", [
    ([0, 0.2, 0.5, 3], 1.0, 3), ([0, 2, 4], 1.0, 1), ([], 1.0, 0), ([1, 1, 1], 0.0, 3),
])
def test_max_in_window_counts(times, window, expected):
    assert max_in_window(np.array(times, dtype=float), window) == expected


def test_max_in_window_weights():
    assert max_in_window(np.array([0.0, 0.5, 5.0]), 1.0, np.array([10.0, 5.0, 100.0])) == 100.0


@pytest.mark.parametrize("times,expected", [([1.0], 0.0), ([], 0.0), ([5, 1, 3], 2.0), ([0, 40, 41], 40.0)])
def test_max_gap_days(times, expected):
    assert max_gap_days(np.array(times, dtype=float)) == expected


def test_cycle_membership_lengths():
    g = nx.DiGraph([("a", "b"), ("b", "a"), ("c", "d"), ("d", "e"), ("e", "c")])
    long_c, recip, cycles = cycle_membership(g, 5)
    assert recip == {"a": 1, "b": 1}
    assert long_c == {"c": 1, "d": 1, "e": 1}
    assert len(cycles) == 1


def test_cycle_membership_length_bound():
    g = nx.DiGraph([(i, (i + 1) % 6) for i in range(6)])
    assert cycle_membership(g, 5)[2] == []
    assert len(cycle_membership(g, 6)[2]) == 1


def test_real_features_shape(result):
    assert result.features.shape == (len(result.data.accounts), len(FEATURE_COLUMNS))
    assert np.isfinite(result.features.to_numpy()).all()


def test_fraud_accounts_share_more_identifiers(result):
    y = result.data.accounts.set_index("account_id")["is_fraud"]
    f = result.features
    assert f.loc[y[y == 1].index, "id_degree"].mean() > f.loc[y[y == 0].index, "id_degree"].mean()
