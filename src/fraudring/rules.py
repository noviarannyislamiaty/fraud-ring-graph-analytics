"""Transparent rule layer. Each rule produces a human-readable reason."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class Rule:
    code: str
    weight: float
    description: str
    predicate: Callable[[pd.DataFrame], pd.Series]


RULES: list[Rule] = [
    Rule("SHARED_DEVICE", 0.20, "device ID shared with 2+ other accounts",
         lambda f: f["share_device"] >= 2),
    Rule("MULTI_ID_OVERLAP", 0.15, "shares 2+ identifier types with 2+ accounts",
         lambda f: f["multi_type_neighbors"] >= 2),
    Rule("SIGNUP_BURST", 0.15, "3+ linked accounts opened within 7 days",
         lambda f: f["nbr_signup_within_7d"] >= 3),
    Rule("SHARED_CARD", 0.10, "card fingerprint used by another account",
         lambda f: f["share_card"] >= 1),
    Rule("SHARED_PHONE", 0.10, "phone number used by another account",
         lambda f: f["share_phone"] >= 1),
    Rule("RAPID_PASS_THROUGH", 0.20, "forwards most inflows within 6 hours (mule pattern)",
         lambda f: (f["fast_forward_frac"] >= 0.5) & (f["tx_in_count"] >= 2)),
    Rule("CIRCULAR_FLOW", 0.15, "part of a 3+ hop transfer cycle with large volume",
         lambda f: (f["cycles_long"] >= 1) & (f["amt_out"] >= 500)),
    Rule("BUST_OUT", 0.20, "dormant 30+ days then 70%+ of outflow in 48 hours",
         lambda f: (f["max_gap_days"] >= 30) & (f["burst_out_share_48h"] >= 0.7) & (f["amt_out"] >= 500)),
]

RULE_BY_CODE = {r.code: r for r in RULES}


def fired_rules(features: pd.DataFrame) -> pd.DataFrame:
    """Boolean matrix (accounts x rule codes)."""
    return pd.DataFrame({r.code: r.predicate(features).astype(bool) for r in RULES}, index=features.index)


def rule_scores(features: pd.DataFrame) -> pd.Series:
    fired = fired_rules(features)
    w = np.array([r.weight for r in RULES])
    score = fired.to_numpy(dtype=float) @ w
    return pd.Series(np.clip(score, 0.0, 1.0), index=features.index, name="rule_score")


def reasons_for(fired_row: pd.Series) -> list[str]:
    return [f"{c}: {RULE_BY_CODE[c].description}" for c, v in fired_row.items() if bool(v)]
