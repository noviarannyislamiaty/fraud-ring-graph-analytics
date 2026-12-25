"""Command line entry point: ``python -m fraudring.cli --out outputs``."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from .casefiles import write_case_files
from .config import GeneratorConfig, PipelineConfig
from .generate import generate
from .pipeline import run_pipeline
from .viz import plot_feature_importance, plot_pr_curves, plot_top_rings


def run_demo(out_dir="outputs", data_dir="data", seed: int = 42, n_legit: int = 3000,
             make_plots: bool = True, api_sample: bool = True) -> dict:
    t0 = time.time()
    out, data_path = Path(out_dir), Path(data_dir)
    out.mkdir(parents=True, exist_ok=True)
    gen_cfg = GeneratorConfig(seed=seed, n_legit=n_legit)
    data = generate(gen_cfg)
    data.save(data_path)
    result = run_pipeline(data, PipelineConfig(seed=seed))

    sc = result.scores.copy()
    sc["community"] = [result.communities[a] for a in sc.index]
    sc["is_fraud_ground_truth"] = data.accounts.set_index("account_id").loc[sc.index, "is_fraud"]
    sc.round(5).to_csv(out / "account_scores.csv")
    result.features.round(5).to_csv(out / "account_features.csv")
    cands = result.candidates.copy()
    cands["members"] = cands["members"].apply(" ".join)
    cands.to_csv(out / "ring_candidates.csv", index=False)
    cases = write_case_files(result, out)

    metrics = dict(result.metrics)
    if make_plots:
        metrics["pr_auc_plot"] = plot_pr_curves(result, out / "pr_curves.png")
        metrics["network_plot_rings"] = plot_top_rings(result, out / "top_rings_network.png")
        imp = plot_feature_importance(result, out / "feature_importance.png")
        imp.round(5).to_csv(out / "feature_importance.csv", index=False)
        metrics["top_features"] = imp.head(5)["feature"].tolist()
    if api_sample:
        from fastapi.testclient import TestClient

        from .api import create_app

        client = TestClient(create_app(result))
        probe = cases[0]["members"][0]["account_id"] if cases else sc.index[0]
        legit = sc[(sc["is_fraud_ground_truth"] == 0)].sort_values("hybrid").index[0]
        sample = {"health": client.get("/health").json(),
                  "flagged_account": client.get(f"/accounts/{probe}/neighbourhood").json(),
                  "low_risk_account": client.get(f"/accounts/{legit}/neighbourhood").json()}
        with open(out / "api_sample.json", "w") as fh:
            json.dump(sample, fh, indent=2)
    metrics["case_files_written"] = len(cases)
    metrics["runtime_seconds"] = round(time.time() - t0, 1)
    metrics["generator_config"] = gen_cfg.to_dict()
    metrics["pipeline_config"] = result.cfg.to_dict()
    with open(out / "metrics.json", "w") as fh:
        json.dump(metrics, fh, indent=2)
    return metrics


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Paloma Pay (fictional) fraud ring detection demo")
    ap.add_argument("--out", default="outputs")
    ap.add_argument("--data", default="data")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--n-legit", type=int, default=3000)
    ap.add_argument("--no-plots", action="store_true")
    args = ap.parse_args(argv)
    m = run_demo(args.out, args.data, args.seed, args.n_legit, make_plots=not args.no_plots)
    a, r = m["account_level_test"], m["ring_level_test"]
    print(f"accounts={m['dataset']['accounts']} fraud={m['dataset']['fraud_accounts']} rings={m['dataset']['true_rings']}")
    print(f"louvain communities={m['graph']['louvain_communities']} modularity={m['graph']['louvain_modularity']:.3f}")
    print(f"split: train={m['split']['train_accounts']} test={m['split']['test_accounts']} "
          f"rings spanning both={m['split']['true_rings_spanning_train_and_test']}")
    for k in ("rule", "logreg", "hgb", "hybrid"):
        v = a[k]
        print(f"account[{k:6s}] P={v['precision']:.3f} R={v['recall']:.3f} F1={v['f1']:.3f} "
              f"PR-AUC={v['pr_auc']:.3f} ROC-AUC={v['roc_auc']:.3f}")
    print(f"ring: candidates={r['n_candidates']} flagged={r['n_flagged']} precision={r['candidate_precision']:.3f} "
          f"true-ring recall={r['true_ring_recall']:.3f} ring PR-AUC={r['ring_pr_auc']:.3f}")
    print(f"case files={m['case_files_written']} runtime={m['runtime_seconds']}s -> {args.out}/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
