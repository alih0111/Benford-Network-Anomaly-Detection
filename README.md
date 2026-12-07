# Benford’s law and network anomaly detection

[Manuscript code](paper/) · [Full feature table (CSV)](features/full_feature_table.csv) · [Schema alignment](paper/schema_align.py)

The revised manuscript uses **first significant digits**. The separate [two-digit experiment](two_digit/) uses a different protocol and should not be used to reproduce the manuscript tables.

## Reading the feature table

The CSV contains 242 distinct predictors across five models. The final five columns give one-based input positions before any missingness indicators. Blanks mean exclusion. The 15 source fields and the eight used for digit analysis match manuscript Table 1. Model widths match Table 2.

| Model | Construction | Width |
|---|---|---:|
| Baseline | Six summaries of 15 fields | 90 |
| Benford only | Five distances for eight fields | 40 |
| Theoretical hybrid | Baseline plus Benford distances | 130 |
| Raw digit hybrid | Baseline plus nine frequencies for eight fields | 162 |
| Empirical hybrid | Baseline plus 40 empirical distances | 130 |

Each complete window has 500 flows. For digit frequencies the extractor takes absolute finite nonzero values and normalizes counts of leading digits 1 through 9. Benford probabilities are log10(1 + 1/d). The distance function clips probabilities at 1e-12 and renormalizes. The standard deviation uses ddof=0.

## Run from the repository root

Use Python 3.11 in a fresh environment. The dictionary needs only a synthetic window.

~~~sh
python -m pip install -r requirements.txt
python paper/export_features.py
~~~

For the experiments, set TEZ_DIR_2017 to the directory of eight CICIDS2017 MachineLearningCVE CSVs and TEZ_PATH_2018 to the merged CSE-CIC-IDS2018 CSV. The external script expects 16,137,183 rows in the specific chronological layout documented in SEG_BOUNDS. Verify those boundaries before using another export. Raw traffic and caches are excluded. Use a fresh local cache and only load your own pickle files.

~~~sh
python paper/run_transfer_2018_merged.py ref
python paper/run_transfer_2018_merged.py train
python paper/revision_analysis.py
python paper/sensitivity_2017.py 0.05
python paper/fold_analysis_2017.py
python paper/run_transfer_2018_merged.py test
python paper/rerun_threshold05.py
python paper/paired_compare_thr05.py
~~~

The first five commands use only 2017 data. The last three require the merged 2018 file or its generated cache. Outputs default to paper/ and paper/tr2018_cache/. The manuscript uses attack share strictly above 5%. Use the explicit stages above because the original all/eval path uses a different 50% cutoff.

## Interpretation and verification

The original reference stage pools benign flows across 2017 before grouped cross-validation. The empirical control therefore has access to held-out 2017 label information. Interpret its in-domain score with caution. The external reference uses 2017 data only.

The feature selectors and logistic regression fold summary were checked on synthetic data. The fold summary is adapted from the original analysis to remove its dependency on separate random forest predictions. The five pooled models were rerun on all 5,657 CICIDS2017 windows. The 2018 results come from archived experiment outputs and were not rerun for this revision.

## Revised manuscript analysis

After the ref and train stages, run `python paper/revision_analysis.py` with scikit-learn installed, TEZ_DIR_2017 set and OPENBLAS_NUM_THREADS=1. This is the primary 2017 pooled analysis for the revised paper. It includes predictions for the negative-only Monday fold (5,657 windows), whereas sensitivity_2017.py at 0.05 skips that fold (4,598 windows) for the secondary threshold analysis. Within-fold AP averages exclude Monday. F1 uses the threshold selected on the pooled out-of-fold predictions and is descriptive.

The script reports refitted group removals, a linear SVM comparison, paired file bootstrap and an in-memory benchmark on Wednesday windows 21 through 520. Timing varies by hardware. External paired resampling draws from all eight source segments and excludes only single-class pooled draws. The six mixed segments are used separately for scenario-level discrimination.

