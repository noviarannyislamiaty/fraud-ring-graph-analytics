"""Ring candidate extraction and ring/account level evaluation."""
from __future__ import annotations

from collections import defaultdict

import networkx as nx
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, precision_recall_fscore_support, roc_auc_score


def extract_ring_candidates(combined: nx.Graph, communities: dict, score: pd.Series,
                            candidate_threshold: float, min_size: int = 3) -> pd.DataFrame:
    """Connected groups of suspicious accounts inside each Louvain community.

    1. keep accounts with ``score >= candidate_threshold``
    2. keep combined-graph edges whose endpoints share a Louvain community
    3. connected components with at least ``min_size`` accounts become candidates

    Returns one row per candidate: ring_key, community, members (list), size, ring_score.
    """
    keep = set(score.index[score.to_numpy() >= candidate_threshold])
    sub = nx.Graph()
    sub.add_nodes_from(keep)
    for a, b in combined.edges():
        if a in keep and b in keep and communities[a] == communities[b]:
            sub.add_edge(a, b)
    comps = [sorted(c) for c in nx.connected_components(sub) if len(c) >= min_size]
    comps.sort(key=lambda c: (-float(score.loc[c].mean()), c[0]))
    rows = []
    for i, c in enumerate(comps):
        rows.append({
            "ring_key": f"RING-{i + 1:03d}",
            "community": communities[c[0]],
            "members": c,
            "size": len(c),
            "ring_score": float(score.loc[c].mean()),
        })
    return pd.DataFrame(rows, columns=["ring_key", "community", "members", "size", "ring_score"])


def label_candidates(cands: pd.DataFrame, accounts: pd.DataFrame, majority: float = 0.5) -> pd.DataFrame:
    acc = accounts.set_index("account_id")
    out = cands.copy()
    fr, dom = [], []
    for mem in out["members"]:
        sub = acc.loc[mem]
        fr.append(float(sub["is_fraud"].mean()))
        rings = sub.loc[sub["ring_id"] != "", "ring_id"]
        dom.append(rings.value_counts().index[0] if len(rings) else "")
    out["fraud_frac"] = fr
    out["is_true_ring"] = (out["fraud_frac"] >= majority).astype(int) if len(out) else []
    out["dominant_true_ring"] = dom
    return out


def account_metrics(y: np.ndarray, score: np.ndarray, threshold: float) -> dict:
    pred = (score >= threshold).astype(int)
    p, r, f, _ = precision_recall_fscore_support(y, pred, average="binary", zero_division=0)
    has_both = len(np.unique(y)) == 2
    return {
        "precision": float(p),
        "recall": float(r),
        "f1": float(f),
        "pr_auc": float(average_precision_score(y, score)) if has_both else float("nan"),
        "roc_auc": float(roc_auc_score(y, score)) if has_both else float("nan"),
        "n": int(len(y)),
        "n_positive": int(np.sum(y)),
        "n_flagged": int(pred.sum()),
    }


def ring_metrics(cands: pd.DataFrame, accounts: pd.DataFrame, threshold: float,
                 eval_accounts: set | None = None, majority: float = 0.5) -> dict:
    """Ring-level metrics.

    * candidate precision: share of flagged candidates (ring_score >= threshold)
      that are true rings (>= ``majority`` fraud members)
    * true-ring recall: share of ground-truth rings with >= ``majority`` of their
      members inside flagged candidates
    * ring PR-AUC: average precision of ring_score over all candidates
    """
    acc = accounts
    if eval_accounts is not None:
        acc = accounts[accounts["account_id"].isin(eval_accounts)]
        cands = cands[[set(m) <= eval_accounts for m in cands["members"]]] if len(cands) else cands
    flagged = cands[cands["ring_score"] >= threshold] if len(cands) else cands
    flagged_members = set(m for mem in flagged["members"] for m in mem) if len(flagged) else set()
    truth = acc[acc["ring_id"] != ""].groupby("ring_id")["account_id"].apply(list)
    detected = {rid: (np.mean([m in flagged_members for m in mem]) >= majority) for rid, mem in truth.items()}
    by_type = defaultdict(list)
    rtype = acc[acc["ring_id"] != ""].groupby("ring_id")["ring_type"].first()
    for rid, d in detected.items():
        by_type[rtype[rid]].append(d)
    labels = cands["is_true_ring"].to_numpy() if len(cands) else np.array([])
    ap = float(average_precision_score(labels, cands["ring_score"])) if len(np.unique(labels)) == 2 else float("nan")
    return {
        "n_candidates": int(len(cands)),
        "n_flagged": int(len(flagged)),
        "candidate_precision": float(flagged["is_true_ring"].mean()) if len(flagged) else 0.0,
        "n_true_rings": int(len(truth)),
        "true_ring_recall": float(np.mean(list(detected.values()))) if detected else 0.0,
        "ring_pr_auc": ap,
        "recall_by_type": {k: float(np.mean(v)) for k, v in sorted(by_type.items())},
    }
