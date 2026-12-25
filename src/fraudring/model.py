"""Leakage-safe split and supervised scoring on graph features."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_recall_curve
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from .features import FEATURE_COLUMNS


def group_split(groups: pd.Series, test_size: float, seed: int) -> tuple[pd.Index, pd.Index]:
    """Assign whole groups to train or test until ~``test_size`` of accounts are in test.

    ``groups`` maps account_id -> group label. No group is ever split.
    """
    rng = np.random.default_rng(seed)
    sizes = groups.value_counts()
    labels = sorted(sizes.index)
    order = rng.permutation(len(labels))
    target = test_size * len(groups)
    test_groups, n_test = set(), 0
    for i in order:
        g = labels[i]
        s = int(sizes[g])
        if n_test + s <= target * 1.05:
            test_groups.add(g)
            n_test += s
        if n_test >= target:
            break
    is_test = groups.isin(test_groups)
    return groups.index[~is_test.to_numpy()], groups.index[is_test.to_numpy()]


def signed_log1p(x):
    return np.sign(x) * np.log1p(np.abs(x))


def make_models(seed: int) -> dict:
    log1p = FunctionTransformer(signed_log1p)
    return {
        "logreg": make_pipeline(log1p, StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced")),
        "hgb": HistGradientBoostingClassifier(max_iter=150, learning_rate=0.08, max_leaf_nodes=15,
                                              l2_regularization=1.0, random_state=seed),
    }


def best_f1_threshold(y: np.ndarray, score: np.ndarray) -> float:
    p, r, t = precision_recall_curve(y, score)
    f1 = 2 * p[:-1] * r[:-1] / np.clip(p[:-1] + r[:-1], 1e-12, None)
    if len(t) == 0:
        return 0.5
    return float(t[int(np.argmax(f1))])


@dataclass
class ModelResult:
    scores: pd.DataFrame  # columns: rule, logreg, hgb, hybrid, split ('train'|'test')
    threshold: float
    final_models: dict
    feature_columns: list


def fit_and_score(features: pd.DataFrame, rule_score: pd.Series, y: pd.Series, groups: pd.Series,
                  test_size: float = 0.3, seed: int = 42, rule_weight: float = 0.4,
                  n_folds: int = 5) -> ModelResult:
    """Train on train groups; return OOF scores for train and held-out scores for test."""
    X = features[FEATURE_COLUMNS]
    tr_idx, te_idx = group_split(groups, test_size, seed)
    scores = pd.DataFrame(index=features.index)
    scores["rule"] = rule_score
    scores["split"] = "train"
    scores.loc[te_idx, "split"] = "test"

    # out-of-fold predictions on train (GroupKFold on the same groups)
    Xtr, ytr, gtr = X.loc[tr_idx], y.loc[tr_idx], groups.loc[tr_idx]
    n_folds = min(n_folds, gtr.nunique())
    if n_folds < 2 or ytr.nunique() < 2 or y.loc[te_idx].nunique() < 2:
        raise ValueError("not enough independent groups/classes for a leakage-safe split; "
                         "use more data or lower hub_max_accounts")
    gkf = GroupKFold(n_splits=n_folds)
    for name in ("logreg", "hgb"):
        oof = pd.Series(np.nan, index=tr_idx)
        for f_tr, f_va in gkf.split(Xtr, ytr, gtr):
            m = make_models(seed)[name]
            m.fit(Xtr.iloc[f_tr], ytr.iloc[f_tr])
            oof.iloc[f_va] = m.predict_proba(Xtr.iloc[f_va])[:, 1]
        scores.loc[tr_idx, name] = oof
    final = {}
    for name, m in make_models(seed).items():
        m.fit(Xtr, ytr)
        final[name] = m
        scores.loc[te_idx, name] = m.predict_proba(X.loc[te_idx])[:, 1]

    scores["hybrid"] = (1 - rule_weight) * scores["hgb"] + rule_weight * scores["rule"]
    thr = best_f1_threshold(y.loc[tr_idx].to_numpy(), scores.loc[tr_idx, "hybrid"].to_numpy())
    return ModelResult(scores, thr, final, list(FEATURE_COLUMNS))
