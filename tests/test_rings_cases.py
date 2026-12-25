import json

import networkx as nx
import numpy as np
import pandas as pd
import pytest

from fraudring.casefiles import (build_case, feature_deviations, internal_transfers, mask_value, ring_cycles,
                                 shared_identifiers, write_case_files)
from fraudring.rings import account_metrics, extract_ring_candidates, label_candidates, ring_metrics


def toy_graph():
    g = nx.Graph()
    g.add_edges_from([("a", "b"), ("b", "c"), ("c", "d"), ("x", "y"), ("y", "z"), ("d", "x")])
    comm = {"a": "C1", "b": "C1", "c": "C1", "d": "C1", "x": "C2", "y": "C2", "z": "C2"}
    score = pd.Series({"a": 0.9, "b": 0.8, "c": 0.7, "d": 0.1, "x": 0.9, "y": 0.9, "z": 0.95})
    return g, comm, score


def test_extract_candidates_basic():
    g, comm, s = toy_graph()
    c = extract_ring_candidates(g, comm, s, 0.5, 3)
    assert len(c) == 2
    assert [sorted(m) for m in c["members"]] == [["x", "y", "z"], ["a", "b", "c"]]  # sorted by ring score
    assert list(c["ring_key"]) == ["RING-001", "RING-002"]


def test_extract_candidates_respect_communities():
    g, comm, s = toy_graph()
    s["d"] = 0.9  # d bridges to x but is in another community
    c = extract_ring_candidates(g, comm, s, 0.5, 3)
    for mem in c["members"]:
        assert len({comm[m] for m in mem}) == 1


@pytest.mark.parametrize("min_size,expected", [(2, 2), (3, 2), (4, 0)])
def test_extract_candidates_min_size(min_size, expected):
    g, comm, s = toy_graph()
    assert len(extract_ring_candidates(g, comm, s, 0.5, min_size)) == expected


def test_extract_candidates_empty():
    g, comm, s = toy_graph()
    c = extract_ring_candidates(g, comm, s, 0.99, 3)
    assert c.empty and list(c.columns) == ["ring_key", "community", "members", "size", "ring_score"]


def test_ring_score_is_member_mean():
    g, comm, s = toy_graph()
    c = extract_ring_candidates(g, comm, s, 0.5, 3)
    row = c[c["community"] == "C1"].iloc[0]
    assert row["ring_score"] == pytest.approx(0.8)


def _toy_accounts():
    return pd.DataFrame({
        "account_id": list("abcdxyz"),
        "is_fraud": [1, 1, 0, 0, 1, 1, 1],
        "ring_id": ["R1", "R1", "", "", "R2", "R2", "R2"],
        "ring_type": ["mule_chain", "mule_chain", "", "", "circular", "circular", "circular"],
    })


def test_label_candidates():
    g, comm, s = toy_graph()
    c = label_candidates(extract_ring_candidates(g, comm, s, 0.5, 3), _toy_accounts())
    by = c.set_index("community")
    assert by.loc["C1", "fraud_frac"] == pytest.approx(2 / 3) and by.loc["C1", "is_true_ring"] == 1
    assert by.loc["C2", "dominant_true_ring"] == "R2"


def test_ring_metrics_toy():
    g, comm, s = toy_graph()
    acc = _toy_accounts()
    c = label_candidates(extract_ring_candidates(g, comm, s, 0.5, 3), acc)
    m = ring_metrics(c, acc, threshold=0.5)
    assert m["n_true_rings"] == 2 and m["true_ring_recall"] == 1.0
    assert m["candidate_precision"] == 1.0
    assert m["recall_by_type"] == {"circular": 1.0, "mule_chain": 1.0}


def test_ring_metrics_threshold_excludes():
    g, comm, s = toy_graph()
    acc = _toy_accounts()
    c = label_candidates(extract_ring_candidates(g, comm, s, 0.5, 3), acc)
    m = ring_metrics(c, acc, threshold=0.85)
    assert m["n_flagged"] == 1 and m["true_ring_recall"] == 0.5


def test_ring_metrics_eval_subset():
    g, comm, s = toy_graph()
    acc = _toy_accounts()
    c = label_candidates(extract_ring_candidates(g, comm, s, 0.5, 3), acc)
    m = ring_metrics(c, acc, 0.5, eval_accounts={"x", "y", "z"})
    assert m["n_candidates"] == 1 and m["n_true_rings"] == 1


@pytest.mark.parametrize("thr,p,r", [(0.5, 1.0, 1.0), (0.85, 1.0, 0.5), (0.05, 0.5, 1.0)])
def test_account_metrics(thr, p, r):
    y = np.array([1, 1, 0, 0])
    s = np.array([0.9, 0.6, 0.4, 0.1])
    m = account_metrics(y, s, thr)
    assert m["precision"] == pytest.approx(p) and m["recall"] == pytest.approx(r)
    assert m["pr_auc"] == pytest.approx(1.0) and m["roc_auc"] == pytest.approx(1.0)


def test_account_metrics_single_class_nan():
    m = account_metrics(np.array([0, 0]), np.array([0.1, 0.2]), 0.5)
    assert np.isnan(m["pr_auc"]) and m["n_positive"] == 0


def test_pipeline_ring_level_recall(result):
    assert result.metrics["ring_level_all_oof"]["true_ring_recall"] >= 0.75


def test_candidates_labelled(result):
    c = result.candidates
    assert {"fraud_frac", "is_true_ring", "dominant_true_ring"} <= set(c.columns)
    assert c["ring_score"].is_monotonic_decreasing


# ------------------------------------------------------------- case files
@pytest.mark.parametrize("value,expected", [("dev_00012abc123", "dev_***c123"), ("abc", "abc***"),
                                            ("12345678", "123***")])
def test_mask_value(value, expected):
    assert mask_value(value) == expected


def test_shared_identifiers_only_shared():
    ids = pd.DataFrame([("a", "device", "d1"), ("b", "device", "d1"), ("a", "phone", "p1"), ("c", "device", "d1")],
                       columns=["account_id", "id_type", "value"])
    out = shared_identifiers(ids, ["a", "b"])
    assert len(out) == 1 and out[0]["accounts"] == ["a", "b"] and out[0]["id_type"] == "device"


def test_internal_transfers_filter():
    tx = pd.DataFrame({"src": ["a", "a", "x"], "dst": ["b", "x", "a"], "amount": [1.0, 2.0, 3.0]})
    assert len(internal_transfers(tx, ["a", "b"])) == 1


def test_ring_cycles_filter():
    assert ring_cycles([["a", "b", "c"], ["a", "x", "b"]], ["a", "b", "c"]) == [["a", "b", "c"]]


def test_feature_deviations(result):
    members = list(result.candidates.iloc[0]["members"])
    dev = feature_deviations(result.features, members, top=3)
    assert len(dev) == 3
    assert all({"feature", "ring_median", "population_median", "robust_z"} <= set(d) for d in dev)


@pytest.fixture(scope="module")
def first_case(result):
    flagged = result.candidates[result.candidates["ring_score"] >= result.model.threshold]
    return build_case(result, flagged.iloc[0])


def test_case_schema(first_case):
    for k in ("ring_key", "client", "size", "ring_score", "priority", "why_flagged", "rule_hits",
              "shared_identifiers", "internal_transfers", "members", "demo_ground_truth"):
        assert k in first_case
    assert first_case["client"].endswith("(fictional)")


def test_case_has_explanations(first_case):
    assert len(first_case["why_flagged"]) >= 1
    assert all(isinstance(s, str) and s for s in first_case["why_flagged"])


def test_case_members_sorted(first_case):
    s = [m["hybrid_score"] for m in first_case["members"]]
    assert s == sorted(s, reverse=True) and len(s) == first_case["size"]


def test_case_masks_identifiers(first_case):
    for d in first_case["shared_identifiers"]:
        assert "***" in d["value_masked"]


def test_case_json_serialisable(first_case):
    json.loads(json.dumps(first_case, default=str))


def test_write_case_files(tmp_path, result):
    cases = write_case_files(result, tmp_path, top=3)
    files = sorted((tmp_path / "case_files").glob("*.json"))
    assert len(files) == len(cases) <= 3
    flagged = pd.read_csv(tmp_path / "flagged_rings.csv")
    assert len(flagged) == int((result.candidates["ring_score"] >= result.model.threshold).sum())
    members = pd.read_csv(tmp_path / "case_file_members.csv")
    assert set(members["ring_key"]) == {c["ring_key"] for c in cases}
