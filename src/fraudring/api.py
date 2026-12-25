"""Optional FastAPI service: score an account's neighbourhood from precomputed results."""
from __future__ import annotations

import networkx as nx
from fastapi import FastAPI, HTTPException, Query

from .casefiles import build_case
from .rules import reasons_for


def neighbourhood_report(result, account_id: str, hops: int = 1, max_nodes: int = 60) -> dict:
    comb = result.graphs.combined
    if account_id not in comb:
        raise KeyError(account_id)
    sc = result.scores
    ego = nx.ego_graph(comb, account_id, radius=hops)
    nodes = sorted(ego.nodes(), key=lambda n: (n != account_id, -float(sc.loc[n, "hybrid"]), n))[:max_nodes]
    nb_scores = sorted((float(sc.loc[n, "hybrid"]) for n in nodes if n != account_id), reverse=True)
    top3 = nb_scores[:3]
    thr = result.model.threshold
    own = float(sc.loc[account_id, "hybrid"])
    nb_risk = float(sum(top3) / len(top3)) if top3 else 0.0
    ring = None
    for _, r in result.candidates.iterrows():
        if account_id in r["members"]:
            ring = {"ring_key": r["ring_key"], "ring_score": round(float(r["ring_score"]), 4),
                    "flagged": bool(r["ring_score"] >= thr), "size": int(r["size"])}
            break
    combined_risk = max(own, 0.5 * own + 0.5 * nb_risk)
    return {
        "account_id": account_id,
        "hops": hops,
        "account_score": round(own, 4),
        "neighbourhood_risk": round(nb_risk, 4),
        "combined_risk": round(combined_risk, 4),
        "threshold": round(thr, 4),
        "decision": "REVIEW" if combined_risk >= thr else "PASS",
        "reasons": reasons_for(result.fired.loc[account_id]),
        "community": result.communities[account_id],
        "ring": ring,
        "neighbourhood_size": len(nodes) - 1,
        "neighbours": [{"account_id": n, "score": round(float(sc.loc[n, "hybrid"]), 4),
                        "suspicious": bool(sc.loc[n, "hybrid"] >= thr)} for n in nodes if n != account_id],
    }


def create_app(result) -> FastAPI:
    app = FastAPI(title="Paloma Pay (fictional) - fraud ring scoring", version="1.0.0")
    flagged = result.candidates[result.candidates["ring_score"] >= result.model.threshold]

    @app.get("/health")
    def health():
        return {"status": "ok", "accounts": int(len(result.scores)), "flagged_rings": int(len(flagged))}

    @app.get("/accounts/{account_id}/neighbourhood")
    def score_account(account_id: str, hops: int = Query(1, ge=1, le=2)):
        try:
            return neighbourhood_report(result, account_id, hops)
        except KeyError:
            raise HTTPException(status_code=404, detail=f"unknown account {account_id}")

    @app.get("/rings")
    def rings(limit: int = Query(20, ge=1, le=500)):
        return [{"ring_key": r["ring_key"], "size": int(r["size"]), "ring_score": round(float(r["ring_score"]), 4),
                 "community": r["community"]} for _, r in flagged.head(limit).iterrows()]

    @app.get("/rings/{ring_key}")
    def ring_case(ring_key: str):
        row = result.candidates[result.candidates["ring_key"] == ring_key]
        if row.empty:
            raise HTTPException(status_code=404, detail=f"unknown ring {ring_key}")
        return build_case(result, row.iloc[0])

    return app
