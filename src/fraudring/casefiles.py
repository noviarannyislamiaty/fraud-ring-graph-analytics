"""Investigator case files: why a ring was flagged, in JSON and CSV."""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from .features import FEATURE_COLUMNS
from .rules import RULE_BY_CODE

KEY_FEATURES = [
    "share_device", "multi_type_neighbors", "nbr_signup_within_7d", "fast_forward_frac",
    "cycles_long", "burst_out_share_48h", "max_gap_days", "amt_out", "triangles", "pagerank",
]


def mask_value(value: str) -> str:
    """Show only the type prefix and last 4 chars of an identifier value."""
    if len(value) <= 8:
        return value[:3] + "***"
    return f"{value[:4]}***{value[-4:]}"


def shared_identifiers(identifiers: pd.DataFrame, members: list[str]) -> list[dict]:
    sub = identifiers[identifiers["account_id"].isin(members)]
    grp = sub.groupby(["id_type", "value"])["account_id"].apply(lambda s: sorted(set(s)))
    out = []
    for (t, v), accs in grp.items():
        if len(accs) >= 2:
            out.append({"id_type": t, "value_masked": mask_value(v), "n_accounts": len(accs), "accounts": accs})
    out.sort(key=lambda d: (-d["n_accounts"], d["id_type"], d["value_masked"]))
    return out


def internal_transfers(transfers: pd.DataFrame, members: list[str]) -> pd.DataFrame:
    m = set(members)
    return transfers[transfers["src"].isin(m) & transfers["dst"].isin(m)]


def ring_cycles(cycles: list, members: list[str]) -> list[list[str]]:
    m = set(members)
    return [c for c in cycles if set(c) <= m]


def feature_deviations(features: pd.DataFrame, members: list[str], top: int = 4) -> list[dict]:
    """Ring median vs. population median, scaled by population IQR (robust z)."""
    pop_med = features[FEATURE_COLUMNS].median()
    q75, q25 = features[FEATURE_COLUMNS].quantile(0.75), features[FEATURE_COLUMNS].quantile(0.25)
    iqr = (q75 - q25).replace(0, np.nan)
    std = features[FEATURE_COLUMNS].std().replace(0, np.nan)
    scale = iqr.fillna(std).fillna(1.0)
    ring_med = features.loc[members, FEATURE_COLUMNS].median()
    z = ((ring_med - pop_med) / scale).replace([np.inf, -np.inf], 0).fillna(0)
    z = z[[c for c in KEY_FEATURES if c in z.index]]
    order = z.abs().sort_values(ascending=False).index[:top]
    return [{"feature": c, "ring_median": round(float(ring_med[c]), 3),
             "population_median": round(float(pop_med[c]), 3), "robust_z": round(float(z[c]), 2)} for c in order]


def build_case(result, ring_row: pd.Series) -> dict:
    data, feats, fired, sc = result.data, result.features, result.fired, result.scores
    members = list(ring_row["members"])
    acc = data.accounts.set_index("account_id")
    rule_counts = fired.loc[members].sum().astype(int)
    rule_counts = rule_counts[rule_counts > 0].sort_values(ascending=False)
    ids = shared_identifiers(data.identifiers, members)
    itx = internal_transfers(data.transfers, members)
    cyc = ring_cycles(result.cycles, members)
    signup = acc.loc[members, "signup_ts"]
    spread_days = float((signup.max() - signup.min()).total_seconds() / 86400)

    why: list[str] = []
    for code, n in rule_counts.items():
        why.append(f"{n}/{len(members)} members: {RULE_BY_CODE[code].description}")
    if ids:
        by_type = defaultdict(int)
        for d in ids:
            by_type[d["id_type"]] += 1
        why.append("shared identifiers inside the ring: " + ", ".join(f"{k} x{v}" for k, v in sorted(by_type.items())))
    if len(itx):
        why.append(f"{len(itx)} transfers between members totalling {itx['amount'].sum():,.2f}")
    if cyc:
        why.append(f"{len(cyc)} closed transfer cycle(s) fully inside the ring")
    if spread_days <= 7 and len(members) >= 3:
        why.append(f"all members opened within {spread_days:.1f} days")

    member_rows = []
    for m in members:
        member_rows.append({
            "account_id": m,
            "hybrid_score": round(float(sc.loc[m, "hybrid"]), 4),
            "model_score": round(float(sc.loc[m, "hgb"]), 4),
            "rule_score": round(float(sc.loc[m, "rule"]), 4),
            "split": sc.loc[m, "split"],
            "signup_date": str(acc.loc[m, "signup_ts"].date()),
            "rules_fired": [c for c in fired.columns if bool(fired.loc[m, c])],
        })
    member_rows.sort(key=lambda r: -r["hybrid_score"])
    return {
        "ring_key": ring_row["ring_key"],
        "client": "Paloma Pay (fictional)",
        "community": ring_row["community"],
        "size": int(ring_row["size"]),
        "ring_score": round(float(ring_row["ring_score"]), 4),
        "priority": "HIGH" if ring_row["ring_score"] >= 0.6 else ("MEDIUM" if ring_row["ring_score"] >= 0.35 else "LOW"),
        "why_flagged": why,
        "rule_hits": {k: int(v) for k, v in rule_counts.items()},
        "top_feature_deviations": feature_deviations(feats, members),
        "shared_identifiers": ids,
        "internal_transfers": {
            "count": int(len(itx)),
            "total_amount": round(float(itx["amount"].sum()), 2),
            "first_ts": str(itx["ts"].min()) if len(itx) else None,
            "last_ts": str(itx["ts"].max()) if len(itx) else None,
        },
        "cycles": cyc[:10],
        "signup_spread_days": round(spread_days, 2),
        "members": member_rows,
        "demo_ground_truth": {
            "fraud_fraction": round(float(ring_row.get("fraud_frac", np.nan)), 3),
            "dominant_true_ring": ring_row.get("dominant_true_ring", ""),
            "note": "ground truth exists only because the data is synthetic; not available in production",
        },
    }


def write_case_files(result, out_dir, top: int | None = None) -> list[dict]:
    out = Path(out_dir)
    (out / "case_files").mkdir(parents=True, exist_ok=True)
    top = top or result.cfg.top_case_files
    flagged = result.candidates[result.candidates["ring_score"] >= result.model.threshold]
    cases = [build_case(result, row) for _, row in flagged.head(top).iterrows()]
    for c in cases:
        with open(out / "case_files" / f"{c['ring_key']}.json", "w") as fh:
            json.dump(c, fh, indent=2, default=str)
    # one CSV row per flagged ring (all flagged, not only top)
    rows = []
    for _, r in flagged.iterrows():
        rows.append({
            "ring_key": r["ring_key"], "community": r["community"], "size": r["size"],
            "ring_score": round(r["ring_score"], 4),
            "split": ",".join(sorted(set(result.scores.loc[r["members"], "split"]))),
            "members": " ".join(r["members"]),
            "fraud_frac_ground_truth": round(r["fraud_frac"], 3),
            "dominant_true_ring": r["dominant_true_ring"],
        })
    pd.DataFrame(rows).to_csv(out / "flagged_rings.csv", index=False)
    # member-level CSV for the top cases
    mrows = [dict(ring_key=c["ring_key"], **{k: (";".join(v) if isinstance(v, list) else v) for k, v in m.items()})
             for c in cases for m in c["members"]]
    pd.DataFrame(mrows).to_csv(out / "case_file_members.csv", index=False)
    return cases
