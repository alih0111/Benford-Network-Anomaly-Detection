"""Build the manuscript dictionary from the actual column selectors."""
import csv
from pathlib import Path
import numpy as np
import pandas as pd
import run_transfer_2018_merged as m

sample = pd.DataFrame({c: np.arange(1., 501.) for c in m.BASE_COLS})
sample[m.LABEL_COL] = "BENIGN"
windows = m.build_windows(sample, "synthetic", {c: m.BENFORD for c in m.BF_COLS})
models = ["baseline", "benford_only", "theoretical_hybrid", "raw_digit_hybrid", "empirical_hybrid"]
positions = {}
for model, select, size in zip(models, m.REPRESENTATIONS.values(), [90, 40, 130, 162, 130], strict=True):
    names = select(windows)
    assert len(names) == len(set(names)) == size
    for i, name in enumerate(names, 1):
        positions.setdefault(name, {})[model] = i
assert len(positions) == 242
definitions = dict(mean="Arithmetic mean", std="Population standard deviation",
    min="Minimum", max="Maximum", median="Median", q90="90th percentile",
    mad="Mean absolute difference in probabilities", ks="Maximum absolute cumulative probability difference",
    kl="Kullback-Leibler divergence (nats)", chi2="Pearson divergence on proportions",
    jsd="Jensen-Shannon divergence (nats)")
path = Path(__file__).resolve().parents[1] / "features/full_feature_table.csv"
with path.open("w", encoding="utf-8", newline="") as f:
    w = csv.writer(f)
    w.writerow(["feature_name", "source_field", "reference", "definition", *models])
    for name, indices in positions.items():
        field, metric = name.rsplit("_", 1)
        ref = "None"
        if field.startswith("emp_"):
            ref = "Empirical benign training distribution"
        elif field.startswith("bf_") and not metric.startswith("d"):
            ref = "Benford"
        field = field.removeprefix("emp_").removeprefix("bf_")
        assert field in m.BASE_COLS
        meaning = definitions.get(metric, "Relative frequency of leading digit " + metric[1:])
        w.writerow([name, field, ref, meaning, *[indices.get(k, "") for k in models]])
