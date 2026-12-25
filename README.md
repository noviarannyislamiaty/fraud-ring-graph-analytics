# Fraud Ring Detection with Graph Analytics

Portfolio project for **Paloma Pay (fictional)**, an invented mobile-wallet company. All data is
synthetic and generated with a fixed seed. No real company, customer or transaction data is used.

## Client problem

Paloma Pay's fraud team reviews accounts one at a time. Organised fraud gets through because each
account looks fine on its own: a ring of synthetic identities opened on the same two phones, a chain of
money mules that pass funds on within hours, groups that move the same money in a circle, and
"bust-out" accounts that sit quiet for months and then empty out in two days. The team wanted to:

1. link accounts that share identifiers (device ID, phone, address, IP, card fingerprint) or move money
   between each other,
2. find candidate rings and rank them by risk,
3. measure precision and recall at the **account** and the **ring** level against a known ground truth, and
4. give investigators a case file that says *why* each ring was flagged.

## Solution

Graph analytics with `networkx` plus classical ML from `scikit-learn`. **No neural networks and no GNNs.**

```
 accounts.csv   identifiers.csv   transfers.csv          (synthetic, seed 42)
      |               |                 |
      |      prune hub identifiers      |                (values shared by >12 accounts, e.g. cafe IPs)
      |               |                 |
      +----> entity-resolution graph    +--> transfer digraph (count, amount)
                (account--account,           |
                 shared id types)            |
                      \                     /
                       +-- combined weighted graph --+
                       |                             |
         connected components                Louvain communities (seed)
                       \                             /
                        +-- split groups (union) ---+    <- leakage-safe train/test unit
                                     |
          per-account graph features (30): identifier sharing, signup burst,
          PageRank, triangles, clustering, directed cycles (3..7 hops),
          pass-through speed, 24h velocity, dormancy + 48h burst, community context
                                     |
           +-------------------------+-------------------------+
           | 8 transparent rules     | HistGradientBoosting    | logistic regression
           | (rule_score, reasons)   | (OOF on train groups)   | (baseline)
           +-------------+-----------+-------------------------+
                         | hybrid = 0.6 * model + 0.4 * rules, threshold = best F1 on train OOF
                         v
       ring candidates = connected suspicious accounts inside one Louvain community
                         |
     metrics (account + ring level)   case files (JSON/CSV)   PNG charts   FastAPI (optional)
```

Key design decisions:

* **Hub pruning.** Identifier values linked to more than 12 accounts (public IPs) are dropped before
  building the identity graph. Otherwise everyone becomes one component.
* **Leakage-safe split.** Members of one ring have near-identical neighbourhood features. A random split
  would put half a ring in train and half in test and inflate the scores. Accounts are grouped by the
  union of identity components and Louvain communities, and whole groups go to train or test. In the demo
  run, **0 of 44 true rings span train and test**. Train scores are out-of-fold (GroupKFold on the same
  groups), so every account has an honest score.
* **Confounders on purpose.** The legitimate population includes households that share an address or a
  tablet, public IP hubs, flat-shares that pay each other in a circle, friends who pay each other back,
  resellers who forward money within hours, and dormant users who return with one large payment.
* **Explainable output.** Every flagged ring gets a case file listing rule hits ("9/9 members: device ID
  shared with 2+ other accounts"), shared identifiers (masked), internal transfers, closed cycles,
  signup spread and the features that deviate most from the population.

## How to run

```bash
pip install -r requirements.txt      # all are common packages; no network needed at runtime
python demo.py                       # about 10 s on CPU; writes data/ and outputs/
python -m pytest -q                  # full test suite
```

Options: `python demo.py --seed 7 --n-legit 2000 --out outputs_alt --data data_alt --no-plots`.

Optional API (scores are precomputed by the pipeline; the API reads them):

```python
from fastapi.testclient import TestClient
from fraudring.pipeline import run_pipeline
from fraudring.api import create_app

client = TestClient(create_app(run_pipeline()))
client.get("/accounts/A03075/neighbourhood?hops=1").json()   # score + neighbours + reasons
client.get("/rings").json()                                  # flagged rings
client.get("/rings/RING-001").json()                         # full case file
```

To serve it, wrap `create_app(run_pipeline())` in a small module and run it with `uvicorn`. That route
was not tested (see below).

## Measured demo results

Real output of `python demo.py` (seed 42):

```
accounts=3257 fraud=257 rings=44
louvain communities=94 modularity=0.678
split: train=2269 test=988 rings spanning both=0
account[rule  ] P=0.449 R=0.574 F1=0.504 PR-AUC=0.597 ROC-AUC=0.867
account[logreg] P=0.990 R=0.944 F1=0.967 PR-AUC=0.988 ROC-AUC=0.998
account[hgb   ] P=1.000 R=0.861 F1=0.925 PR-AUC=0.996 ROC-AUC=0.999
account[hybrid] P=0.990 R=0.917 F1=0.952 PR-AUC=0.958 ROC-AUC=0.981
ring: candidates=33 flagged=17 precision=1.000 true-ring recall=1.000 ring PR-AUC=1.000
case files=41 runtime=9.2s -> outputs/
```

The account rows are on the held-out test split (988 accounts, 108 fraud, base rate 0.109). Thresholds:
rules 0.30, logreg/hgb 0.50, hybrid 0.2295 (best F1 on train OOF scores).

| Item (from `outputs/metrics.json`) | Value |
|---|---|
| Identity edges / transfer edges | 1,633 / 10,635 |
| Hub identifiers pruned | 25 |
| Directed cycles of 3-7 hops | 1,672 |
| Hybrid account recall by ring type (test) | bust-out 0.714, circular 0.955, mule chain 0.867, synthetic identity 1.000 |
| Ring level, test split | 33 candidates, 17 flagged, precision 1.000, 17/17 true rings found |
| Ring level, all accounts (train OOF + test) | 97 candidates, 41 flagged, precision 1.000, true-ring recall 0.955 (42/44) |
| Top 3 permutation-importance features | `nbr_signup_spread_days`, `amt_in`, `uniq_counterparties` |

How to read these numbers:

* The gradient-boosting model alone has the best account PR-AUC (0.996). The hybrid blend has a lower
  PR-AUC (0.958) but higher recall at its threshold (0.917 vs 0.861). It is kept because the rule part
  gives investigators plain-language reasons. Rules alone are weak (PR-AUC 0.597) because the legitimate
  confounders trigger them too.
* Ring-level scores are perfect on the test split. That reflects how cleanly the synthetic rings are
  built. It is **not** a promise for real data (see limitations).
* A true ring counts as found when at least 50% of its members fall inside flagged candidates. A
  candidate counts as a true ring when at least 50% of its members are fraud.

### Outputs

| File | Content |
|---|---|
| `outputs/pr_curves.png` | Account-level PR curves (4 scorers, test split) and ring-level PR curve |
| `outputs/top_rings_network.png` | One flagged ring per dominant pattern (shared device, pass-through, cycle, bust-out) with 1-hop neighbours |
| `outputs/feature_importance.png` / `.csv` | Permutation importance of the gradient-boosting model on the test split |
| `outputs/case_files/RING-*.json` | 41 investigator case files (one per flagged ring) |
| `outputs/flagged_rings.csv`, `case_file_members.csv` | Flat CSV versions for spreadsheets |
| `outputs/account_scores.csv`, `account_features.csv`, `ring_candidates.csv` | All scores, features and candidates |
| `outputs/api_sample.json` | Sample API responses (flagged account vs low-risk account) |
| `outputs/metrics.json` | Every metric above, plus the configs used |
| `data/*.csv` | The generated synthetic dataset |

## What is tested vs not tested

Tested (`python -m pytest -q`, 194 tests, all passing):

* generator: determinism, ring counts and sizes per type, ring mechanics (shared devices, full cycles,
  chained mules, pre-window bust-out accounts), table integrity, save/load
* graph: hub pruning boundaries, identity edge attributes, transfer aggregation, combined weights, stable
  component labels, Louvain separating two cliques and staying deterministic, split-group join
* features: hand-built 6-account graph with known answers (sharing counts, signup burst, pass-through,
  fast-forward, 3-cycle and 2-cycle, dormancy burst, PageRank scaling) and helper edge cases
* rules: each rule fires at its threshold and not below; score sums and clipping; reasons text
* model: group split never splits a group, hits the target size, is deterministic; no true ring spans the
  split; scores in [0, 1]; hybrid formula; model beats rules; error when there are too few groups
* rings and case files: candidate extraction (communities respected, minimum size, ordering), labels,
  ring and account metrics on toy data, case-file schema, masking and CSV writers
* API through FastAPI `TestClient`: health, neighbourhood for flagged and low-risk accounts, hop
  validation (422), unknown ids (404), ring list and ring case
* PNG creation for all three charts, `run_demo` and the CLI end to end on smaller datasets

Not tested / limitations:

* **Synthetic data only.** Rings are cleaner than real ones (for example, fraud amounts are drawn from
  different ranges than most legitimate users, which is why `amt_in` ranks high). Expect much lower
  numbers on real wallet data, where labels are also delayed and incomplete.
* Running the API as a live server with `uvicorn`, concurrency, authentication and latency.
* Scale: tested at about 3,300 accounts. Cycle enumeration and Louvain need more care (sampling,
  incremental updates, a graph database) at millions of accounts.
* Rule weights and thresholds are hand-set for this demo, not tuned with investigators.
* Ring candidates depend on the Louvain partition. A ring split across two communities would be broken up.
* No temporal back-testing (training on earlier months, testing on later months) and no drift monitoring.
* The `demo_ground_truth` block in case files exists only because the data is synthetic.

## Project layout

```
src/fraudring/
  config.py      generator and pipeline settings
  generate.py    synthetic accounts, identifiers, transfers, injected rings
  graph.py       hub pruning, identity / transfer / combined graphs, components, Louvain, split groups
  features.py    30 per-account graph and velocity features
  rules.py       8 transparent rules with reasons
  model.py       group split, OOF training, logistic regression and gradient boosting
  rings.py       ring candidate extraction, account- and ring-level metrics
  casefiles.py   investigator case files (JSON + CSV)
  viz.py         PR curves, ring network plots, feature importance (matplotlib, Agg)
  api.py         optional FastAPI app
  cli.py         run_demo() and command line
demo.py          python demo.py
tests/           pytest suite
```
