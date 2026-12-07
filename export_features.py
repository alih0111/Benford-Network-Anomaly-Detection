"""Export model column names and positions using a synthetic window."""
import csv
import sys
import tempfile
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
from thesis_benford.config import FLOW_FIELDS, FlowExperimentConfig
from thesis_benford.flow import (REPRESENTATIONS, build_window_dataset,
                                 feature_matrix, fit_empirical_benign_reference)

definitions = dict(mean="Arithmetic mean", std="Population standard deviation",
                   median="Median", min="Minimum", max="Maximum", p90="90th percentile",
                   n_requests="Number of flows in the window",
                   mad="Mean absolute difference in bin probabilities",
                   chi_square="Sum of squared probability differences divided by reference probabilities (epsilon floor)",
                   ks="Maximum absolute cumulative probability difference",
                   kl="Kullback-Leibler divergence from observed to reference (nats)",
                   jsd="Jensen-Shannon divergence (nats)")
with tempfile.TemporaryDirectory() as folder:
    path = Path(folder) / "sample.csv"
    pd.DataFrame([{**dict.fromkeys(FLOW_FIELDS, i+10), "Label":"BENIGN"}
                  for i in range(500)]).to_csv(path, index=False)
    data = build_window_dataset([path], FlowExperimentConfig())
ref = fit_empirical_benign_reference(data.digit_counts, [0])
columns = {}
for rep in REPRESENTATIONS:
    matrix, names = feature_matrix(data, rep, ref)
    assert matrix.shape[1] == len(set(names)) == len(names)
    print(rep, len(names))
    for position, name in enumerate(names, 1):
        columns.setdefault(name, {})[rep] = position
assert len(columns) == 1591
with (ROOT / "features/full_feature_table.csv").open("w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)
    writer.writerow(["feature_name","family","source_field","measure","definition",*REPRESENTATIONS])
    for name, positions in columns.items():
        parts = name.split("__")
        metric = parts[-1]
        description = definitions.get(metric, f"Proportion of valid magnitudes starting with {metric}")
        writer.writerow([name, parts[0], parts[1] if len(parts)==3 else "All flows",
                         metric, description, *[positions.get(r,"") for r in REPRESENTATIONS]])
