import json

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from fraudring.api import create_app, neighbourhood_report
from fraudring.cli import main, run_demo
from fraudring.viz import plot_feature_importance, plot_pr_curves, plot_top_rings, select_diverse_rings


@pytest.fixture(scope="module")
def client(result):
    return TestClient(create_app(result))


@pytest.fixture(scope="module")
def flagged_member(result):
    flagged = result.candidates[result.candidates["ring_score"] >= result.model.threshold]
    return flagged.iloc[0]["members"][0]


def test_health(client, result):
    r = client.get("/health")
    assert r.status_code == 200 and r.json()["status"] == "ok"
    assert r.json()["accounts"] == len(result.scores)


def test_neighbourhood_flagged(client, flagged_member):
    r = client.get(f"/accounts/{flagged_member}/neighbourhood")
    body = r.json()
    assert r.status_code == 200
    assert body["decision"] == "REVIEW" and body["ring"]["flagged"] is True


def test_neighbourhood_low_risk(client, result):
    sc = result.scores
    acc = result.data.accounts.set_index("account_id")
    legit = sc[acc.loc[sc.index, "is_fraud"] == 0].sort_values("hybrid").index[0]
    body = client.get(f"/accounts/{legit}/neighbourhood").json()
    assert body["decision"] == "PASS" and body["reasons"] == []


@pytest.mark.parametrize("hops", [1, 2])
def test_neighbourhood_hops(client, flagged_member, hops):
    body = client.get(f"/accounts/{flagged_member}/neighbourhood", params={"hops": hops}).json()
    assert body["hops"] == hops and body["neighbourhood_size"] >= 1


def test_two_hops_not_smaller(result, flagged_member):
    a = neighbourhood_report(result, flagged_member, 1)
    b = neighbourhood_report(result, flagged_member, 2)
    assert b["neighbourhood_size"] >= a["neighbourhood_size"]


@pytest.mark.parametrize("hops", [0, 3])
def test_neighbourhood_invalid_hops(client, flagged_member, hops):
    assert client.get(f"/accounts/{flagged_member}/neighbourhood", params={"hops": hops}).status_code == 422


def test_unknown_account_404(client):
    assert client.get("/accounts/NOPE/neighbourhood").status_code == 404


def test_rings_list(client, result):
    body = client.get("/rings", params={"limit": 2}).json()
    assert 1 <= len(body) <= 2 and body[0]["ring_key"].startswith("RING-")


def test_ring_case_endpoint(client, result):
    key = result.candidates.iloc[0]["ring_key"]
    body = client.get(f"/rings/{key}").json()
    assert body["ring_key"] == key and "why_flagged" in body


def test_ring_case_unknown(client):
    assert client.get("/rings/RING-999").status_code == 404


def test_combined_risk_not_below_own(result, flagged_member):
    r = neighbourhood_report(result, flagged_member)
    assert r["combined_risk"] >= r["account_score"]


# ----------------------------------------------------------------- viz
def _check_png(path, min_w=600):
    with Image.open(path) as im:
        assert im.format == "PNG" and im.size[0] >= min_w


def test_pr_curve_png(tmp_path, result):
    aps = plot_pr_curves(result, tmp_path / "pr.png")
    _check_png(tmp_path / "pr.png")
    assert set(aps) >= {"rule", "logreg", "hgb", "hybrid"}


def test_network_png(tmp_path, result):
    keys = plot_top_rings(result, tmp_path / "net.png")
    _check_png(tmp_path / "net.png")
    assert 1 <= len(keys) <= 4 and len(set(keys)) == len(keys)


def test_select_diverse_rings_are_flagged(result):
    sel = select_diverse_rings(result, 4)
    assert (sel["ring_score"] >= result.model.threshold).all()


def test_feature_importance_png(tmp_path, result):
    imp = plot_feature_importance(result, tmp_path / "fi.png")
    _check_png(tmp_path / "fi.png")
    assert len(imp) == len(result.model.feature_columns)


# ----------------------------------------------------------------- CLI
@pytest.fixture(scope="module")
def demo_run(tmp_path_factory):
    base = tmp_path_factory.mktemp("demo")
    m = run_demo(base / "out", base / "data", seed=11, n_legit=700, make_plots=False, api_sample=True)
    return base, m


def test_demo_outputs_exist(demo_run):
    base, _ = demo_run
    for f in ("metrics.json", "account_scores.csv", "ring_candidates.csv", "flagged_rings.csv", "api_sample.json",
              "account_features.csv"):
        assert (base / "out" / f).exists()
    for f in ("accounts.csv", "identifiers.csv", "transfers.csv"):
        assert (base / "data" / f).exists()


def test_demo_metrics_json(demo_run):
    base, m = demo_run
    saved = json.loads((base / "out" / "metrics.json").read_text())
    assert saved["dataset"]["accounts"] == m["dataset"]["accounts"]
    assert "ring_level_test" in saved and "account_level_test" in saved


def test_cli_main(tmp_path, capsys):
    rc = main(["--out", str(tmp_path / "o"), "--data", str(tmp_path / "d"), "--n-legit", "600", "--no-plots",
               "--seed", "5"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "account[hgb" in out and "ring:" in out
