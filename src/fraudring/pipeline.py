"""End-to-end pipeline: data -> graphs -> features -> scores -> rings -> metrics."""
from __future__ import annotations

from dataclasses import dataclass, field

import networkx as nx
import pandas as pd

from .config import GeneratorConfig, PipelineConfig
from .features import compute_features
from .generate import Dataset, generate
from .graph import GraphBundle, build_graphs, identity_components, louvain_communities, split_groups
from .model import ModelResult, fit_and_score
from .rings import account_metrics, extract_ring_candidates, label_candidates, ring_metrics
from .rules import fired_rules, rule_scores


@dataclass
class PipelineResult:
    data: Dataset
    cfg: PipelineConfig
    graphs: GraphBundle
    components: dict
    communities: dict
    groups: dict
    features: pd.DataFrame
    cycles: list
    fired: pd.DataFrame
    model: ModelResult
    candidates: pd.DataFrame
    metrics: dict = field(default_factory=dict)

    @property
    def scores(self) -> pd.DataFrame:
        return self.model.scores


def run_pipeline(data: Dataset | None = None, cfg: PipelineConfig | None = None,
                 gen_cfg: GeneratorConfig | None = None) -> PipelineResult:
    cfg = cfg or PipelineConfig()
    data = data or generate(gen_cfg or GeneratorConfig(seed=cfg.seed))
    acc = data.accounts
    graphs = build_graphs(acc, data.identifiers, data.transfers, cfg)
    comps = identity_components(graphs.identity)
    comms = louvain_communities(graphs.combined, cfg)
    groups = split_groups(comps, comms)
    feats, cycles = compute_features(acc, data.transfers, graphs, comms, cfg)
    fired = fired_rules(feats)
    rscore = rule_scores(feats)
    y = acc.set_index("account_id")["is_fraud"].loc[feats.index]
    g = pd.Series(groups).loc[feats.index]
    model = fit_and_score(feats, rscore, y, g, cfg.test_size, cfg.seed, cfg.hybrid_rule_weight)
    sc = model.scores
    cand_thr = model.threshold * 0.5
    cands = extract_ring_candidates(graphs.combined, comms, sc["hybrid"], cand_thr, cfg.min_ring_size)
    cands = label_candidates(cands, acc, cfg.ring_fraud_majority)

    test_ids = set(sc.index[sc["split"] == "test"])
    te = sc.loc[sorted(test_ids)]
    y_te = y.loc[te.index].to_numpy()
    acc_m = {}
    for name in ("rule", "logreg", "hgb", "hybrid"):
        thr = model.threshold if name == "hybrid" else 0.5
        if name == "rule":
            thr = 0.3
        acc_m[name] = account_metrics(y_te, te[name].to_numpy(), thr)
    # per ring type recall (hybrid, test)
    acc_idx = acc.set_index("account_id")
    rt = acc_idx.loc[te.index, "ring_type"]
    rec_type = {}
    for t in sorted(set(rt) - {""}):
        mask = (rt == t).to_numpy()
        rec_type[t] = float((te["hybrid"].to_numpy()[mask] >= model.threshold).mean())
    leak_rings = acc[acc["ring_id"] != ""].groupby("ring_id")["account_id"].apply(
        lambda m: len(set(sc.loc[list(m), "split"])) > 1)
    metrics = {
        "dataset": {
            "accounts": int(len(acc)),
            "fraud_accounts": int(acc["is_fraud"].sum()),
            "true_rings": int(acc.loc[acc["ring_id"] != "", "ring_id"].nunique()),
            "identifier_links": int(len(data.identifiers)),
            "transfers": int(len(data.transfers)),
            "pruned_hub_identifiers": int(len(graphs.pruned_values)),
        },
        "graph": {
            "identity_edges": int(graphs.identity.number_of_edges()),
            "transfer_edges": int(graphs.transfers.number_of_edges()),
            "identity_components": int(len(set(comps.values()))),
            "louvain_communities": int(len(set(comms.values()))),
            "louvain_modularity": float(nx.community.modularity(
                graphs.combined, _as_sets(comms), weight="weight")),
            "split_groups": int(len(set(groups.values()))),
            "directed_cycles_3plus": int(len(cycles)),
        },
        "split": {
            "train_accounts": int((sc["split"] == "train").sum()),
            "test_accounts": int((sc["split"] == "test").sum()),
            "test_fraud_accounts": int(y_te.sum()),
            "true_rings_spanning_train_and_test": int(leak_rings.sum()),
        },
        "hybrid_threshold": float(model.threshold),
        "candidate_threshold": float(cand_thr),
        "account_level_test": acc_m,
        "account_recall_by_ring_type_test": rec_type,
        "ring_level_test": ring_metrics(cands, acc, model.threshold, test_ids, cfg.ring_fraud_majority),
        "ring_level_all_oof": ring_metrics(cands, acc, model.threshold, None, cfg.ring_fraud_majority),
    }
    return PipelineResult(data, cfg, graphs, comps, comms, groups, feats, cycles, fired, model, cands, metrics)


def _as_sets(partition: dict) -> list[set]:
    out: dict = {}
    for n, c in partition.items():
        out.setdefault(c, set()).add(n)
    return list(out.values())
