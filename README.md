# Perturb-Selection

Code and results for a study of feature selection in ML-based network intrusion detection.

**Question:** does a hand-curated set of 35 flow features (**PS**) detect SSH brute-force tools that were never seen in training as well as, or better than, the full feature pool or automatically selected features?

![TPR on the held-out attack family vs. number of training families](results/figures/F3_tpr_vs_m.png)

*Detection rate on an unseen attack family as the number of training families grows, with the number of malicious training flows held constant.*

## Findings

- **PS helps most when training diversity is low.** Trained on a single attack family, PS has the highest mean TPR for four of the five models. XGB is the exception, where High-card leads.
- **The advantage disappears as diversity grows.** Trained on seven families, PS is not the top feature set for any model.
- **Training on more attack families helps every combination tested.** The gain is significant for all 30 feature set × model pairs (Holm-corrected). Averaged over all of them, TPR rises from 0.62 to 0.94.
- **PS beats random 35-feature sets for RF and SVM**, but not significantly for XGB, DT, or MLP.
- **Most head-to-head differences are not significant.** In the diversity experiment, PS significantly beats the other five sets only for SVM. In the 30-split selection comparison, no difference between PS and an alternative is significant for any model.

Mean TPR on the held-out family, at a 2% false positive rate:

| Model | PS, 1 family | Best alternative, 1 family | PS, 7 families | Best alternative, 7 families |
|---|---|---|---|---|
| RF  | **0.959** | 0.880 (RFE)       | 0.997 | **1.000** (All, High-card) |
| SVM | **0.907** | 0.571 (mRMR)      | 0.991 | **0.995** (All) |
| XGB | 0.735     | **0.792** (High-card) | 0.902 | **0.977** (RFE) |
| DT  | **0.491** | 0.382 (MI)        | 0.885 | **0.919** (All) |
| MLP | **0.789** | 0.730 (High-card) | 0.947 | **0.982** (High-card) |

All tables are in [`results/tables/TABLES.md`](results/tables/TABLES.md).

## Study design

| | |
|---|---|
| **Data** | 46,824 CIC-format network flows: 29,856 malicious, 16,968 benign |
| **Attack families** | hydra, medusa, metasploit, ncrack, nmap, paramiko, patator, sshpass |
| **Models** | random forest (RF), RBF SVM, XGBoost (XGB), decision tree (DT), neural network (MLP) |
| **Metric** | TPR on attack families excluded from training, at a fixed 2% FPR on held-out benign flows |

**Feature sets**

| Name | Description |
|---|---|
| PS | The curated set, 35 features ([list](replication/core/green.txt)) |
| All | The full pool of 83 features |
| MI, mRMR, RFE | Automatic selection, with 35 features or a cross-validated number |
| High-card | The 35 features with the most distinct values |

Flow ID, source and destination IP, source port, and timestamp are excluded from every set because they leak the label.

**Experiments**

| ID | Question |
|---|---|
| E1 | Is PS better than random feature sets of the same size? |
| E2 | Is PS better than automatically selected features? |
| E3 | Does training on more attack families help, and does it depend on the feature set? |
| E4 | Is the gain from training diversity statistically significant? |
| ID-F1 | Does F1 on known attacks predict detection of unseen ones? |

> **Naming:** the code and some tables use earlier labels. `Green` is PS, and `DNN` is MLP.

## Repository layout

```
replication/        Code for every experiment, table, and figure
  core/             Shared library and feature-set lists
  experiments/      Training and scoring
  analysis/         Statistical tests and tables
  figures/          Plotting scripts
  config/           Frozen design decisions
  run/run_all.sh    Runs the full pipeline
results/            Outputs
  figures/          PDF and PNG figures
  tables/           CSV, LaTeX, and Markdown tables
  calculations/     Sanity checks and test output
  data/             Per-run scores for some of the experiments
```

For more detail, see the [replication guide](replication/README.md) and the [results index](results/README.md).

## Reproducing the results

**The raw flow data is not included in this repository.** Neither are the cached scores for E1, E2, and E3, so regenerating every table requires the data.

1. Arrange the data as follows. Each malicious filename must start with its family name, such as `hydra`.

   ```
   <data_root>/
     CIC-malicious/*.csv
     CIC-benign/*.csv
   ```

2. Install the dependencies (Python 3.11 or later):

   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   pip install -r replication/requirements.txt xgboost
   ```

3. Run the pipeline:

   ```bash
   export PSGREEN_ROOT=/path/to/data_root
   bash replication/run/run_all.sh
   ```

Output goes to `cache/`, `results/`, and `figures/` inside the data root, not to this repository. To try a single model first, pass its name to an experiment script:

```bash
python replication/experiments/e3_diversity.py RF
```
