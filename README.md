# Benford's law for network anomaly detection

This repository compares statistical flow summaries with first-two-digit features on CICIDS2017. Each observation is a window of consecutive flows from one source file.

## Feature dictionary

[Full feature table (CSV)](features/full_feature_table.csv) lists 1,591 distinct predictor names across six experiments. The last six columns give one-based positions in each input matrix. A blank means that the predictor is excluded. Labels and file identifiers are excluded from the dictionary.

| Representation | Inputs | Columns |
|---|---|---:|
| baseline | Six summaries of 15 fields plus flow count | 91 |
| theoretical_benford | Five distances per field from Benford probabilities | 75 |
| empirical_benign_control | Five distances per field from the benign training distribution | 75 |
| raw_digit_control | Frequencies of 10 through 99 for each field | 1,350 |
| hybrid_theoretical | Baseline and theoretical distances | 166 |
| hybrid_empirical | Baseline and empirical distances | 166 |

For each field, digit frequencies use finite, nonzero absolute values. The theoretical probability of prefix d is log10(1 + 1/d). Empirical references pool counts from benign training windows within each fold. The chi-square feature uses proportions without a sample-size multiplier. See [feature calculations](src/thesis_benford/flow.py) and [field aliases](src/thesis_benford/config.py).

## Reproduce the experiment

Use Python 3.11 in a fresh environment. Obtain the eight MachineLearningCVE CSV files from [CICIDS2017](https://www.unb.ca/cic/datasets/ids-2017.html) and place them under data/CICIDS2017. The data are distributed by their provider.

~~~sh
python -m pip install -r requirements.txt
python -m unittest discover -s tests
python export_features.py
python run_flow_experiment.py --train-dir data/CICIDS2017 --output-dir results/flow_experiment
python -m streamlit run app_dashboard.py
~~~

Tests and dictionary generation use synthetic data and can run before downloading CICIDS2017. The optional Persian dashboard reads saved results. Run python run_flow_experiment.py --help for additional options.

Default windows contain 500 flows. A final partial window is retained with at least 100 flows. A window is positive when more than 5% of its flows are attacks. Evaluation uses logistic regression and stratified grouped cross-validation by source file, with threshold selection inside the training split.
