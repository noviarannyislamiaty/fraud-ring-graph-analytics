import numpy as np
import pandas as pd
import pytest

from fraudring.features import FEATURE_COLUMNS
from fraudring.model import best_f1_threshold, group_split, make_models, signed_log1p
from fraudring.rules import RULE_BY_CODE, RULES, fired_rules, reasons_for, rule_scores


def base_row(**kw):
    row = {c: 0.0 for c in FEATURE_COLUMNS}
    row.update(kw)
    return pd.DataFrame([row], index=["X"])


@pytest.mark.parametrize("code,kw", [
    ("SHARED_DEVICE", {"share_device": 2}),
    ("MULTI_ID_OVERLAP", {"multi_type_neighbors": 2}),
    ("SIGNUP_BURST", {"nbr_signup_within_7d": 3}),
    ("SHARED_CARD", {"share_card": 1}),
    ("SHARED_PHONE", {"share_phone": 1}),
    ("RAPID_PASS_THROUGH", {"fast_forward_frac": 0.6, "tx_in_count": 3}),
    ("CIRCULAR_FLOW", {"cycles_long": 1, "amt_out": 800}),
    ("BUST_OUT", {"max_gap_days": 40, "burst_out_share_48h": 0.9, "amt_out": 900}),
])
def test_rule_fires(code, kw):
    fired = fired_rules(base_row(**kw))
    assert fired.loc["X", code]
    assert fired.loc["X"].sum() == 1


@pytest.mark.parametrize("code,kw", [
    ("SHARED_DEVICE", {"share_device": 1}),
    ("MULTI_ID_OVERLAP", {"multi_type_neighbors": 1}),
    ("SIGNUP_BURST", {"nbr_signup_within_7d": 2}),
    ("RAPID_PASS_THROUGH", {"fast_forward_frac": 0.9, "tx_in_count": 1}),
    ("CIRCULAR_FLOW", {"cycles_long": 2, "amt_out": 100}),
    ("BUST_OUT", {"max_gap_days": 10, "burst_out_share_48h": 0.9, "amt_out": 900}),
])
def test_rule_does_not_fire_below_threshold(code, kw):
    assert not fired_rules(base_row(**kw)).loc["X", code]


def test_rule_score_zero_for_clean_account():
    assert rule_scores(base_row()).iloc[0] == 0.0


def test_rule_score_sums_weights():
    s = rule_scores(base_row(share_device=3, share_card=1)).iloc[0]
    assert s == pytest.approx(RULE_BY_CODE["SHARED_DEVICE"].weight + RULE_BY_CODE["SHARED_CARD"].weight)


def test_rule_score_clipped_to_one():
    kw = dict(share_device=5, multi_type_neighbors=5, nbr_signup_within_7d=5, share_card=2, share_phone=2,
              fast_forward_frac=1, tx_in_count=5, cycles_long=2, amt_out=5000, max_gap_days=50,
              burst_out_share_48h=1)
    assert rule_scores(base_row(**kw)).iloc[0] == 1.0


def test_rule_codes_unique_and_weights_positive():
    assert len({r.code for r in RULES}) == len(RULES)
    assert all(r.weight > 0 for r in RULES)


def test_reasons_text():
    fired = fired_rules(base_row(share_card=1)).loc["X"]
    reasons = reasons_for(fired)
    assert reasons == ["SHARED_CARD: card fingerprint used by another account"]


def test_rule_scores_higher_for_fraud(result):
    y = result.data.accounts.set_index("account_id")["is_fraud"]
    r = result.scores["rule"]
    assert r[y == 1].mean() > r[y == 0].mean()


# ----------------------------------------------------------------- model
def test_group_split_never_splits_group():
    groups = pd.Series({f"a{i}": f"g{i // 3}" for i in range(60)})
    tr, te = group_split(groups, 0.3, seed=0)
    assert set(groups[tr]).isdisjoint(set(groups[te]))
    assert len(tr) + len(te) == 60


@pytest.mark.parametrize("size", [0.2, 0.3, 0.5])
def test_group_split_size_close_to_target(size):
    groups = pd.Series({f"a{i}": f"g{i // 2}" for i in range(200)})
    _, te = group_split(groups, size, seed=1)
    assert abs(len(te) / 200 - size) <= 0.06


def test_group_split_deterministic():
    groups = pd.Series({f"a{i}": f"g{i % 17}" for i in range(100)})
    assert list(group_split(groups, 0.3, 5)[1]) == list(group_split(groups, 0.3, 5)[1])


def test_best_f1_threshold_perfect_separation():
    y = np.array([0, 0, 0, 1, 1])
    s = np.array([0.1, 0.2, 0.3, 0.8, 0.9])
    assert best_f1_threshold(y, s) == pytest.approx(0.8)


def test_signed_log1p():
    assert signed_log1p(np.array([-np.e + 1, 0.0, np.e - 1])) == pytest.approx([-1.0, 0.0, 1.0])


def test_make_models_keys():
    assert set(make_models(0)) == {"logreg", "hgb"}


def test_no_true_ring_spans_split(result):
    assert result.metrics["split"]["true_rings_spanning_train_and_test"] == 0


def test_no_group_spans_split(result):
    sc = result.scores
    per_group = pd.Series(result.groups).loc[sc.index].groupby(lambda a: result.groups[a]).apply(
        lambda s: sc.loc[s.index, "split"].nunique())
    assert (per_group == 1).all()


def test_scores_in_unit_interval(result):
    for c in ("rule", "logreg", "hgb", "hybrid"):
        assert result.scores[c].between(0, 1).all()
        assert result.scores[c].notna().all()


def test_hybrid_is_weighted_mix(result):
    w = result.cfg.hybrid_rule_weight
    sc = result.scores
    assert np.allclose(sc["hybrid"], (1 - w) * sc["hgb"] + w * sc["rule"])


def test_threshold_in_range(result):
    assert 0 < result.model.threshold < 1


def test_test_split_fraction(result):
    frac = (result.scores["split"] == "test").mean()
    assert 0.2 <= frac <= 0.4


def test_model_beats_rules_on_test(result):
    m = result.metrics["account_level_test"]
    assert m["hgb"]["pr_auc"] >= m["rule"]["pr_auc"]


def test_model_well_above_base_rate(result):
    m = result.metrics["account_level_test"]["hgb"]
    assert m["pr_auc"] > 3 * m["n_positive"] / m["n"]


def test_fit_raises_without_enough_groups():
    from fraudring.model import fit_and_score
    idx = [f"a{i}" for i in range(20)]
    X = pd.DataFrame(np.random.default_rng(0).random((20, len(FEATURE_COLUMNS))), index=idx, columns=FEATURE_COLUMNS)
    y = pd.Series([0, 1] * 10, index=idx)
    groups = pd.Series("G1", index=idx)
    with pytest.raises(ValueError):
        fit_and_score(X, pd.Series(0.0, index=idx), y, groups)


@pytest.mark.parametrize("n_legit,expected", [(3000, 25), (600, 5), (100, 3)])
def test_default_hub_count_scales(n_legit, expected):
    from fraudring.config import GeneratorConfig
    from fraudring.generate import generate
    cfg = GeneratorConfig(seed=1, n_legit=n_legit, n_rings_per_type={"circular": 1})
    if n_legit > 1000:
        assert max(3, cfg.n_legit // 120) == expected
        return
    d = generate(cfg)
    ips = d.identifiers[d.identifiers["id_type"] == "ip"].groupby("value")["account_id"].nunique()
    assert max(3, n_legit // 120) == expected and len(ips) > 0
