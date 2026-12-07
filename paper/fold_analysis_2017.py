"""Pooled and within-fold AP for the five logistic regression models."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import run_transfer_2018_merged as m
from sensitivity_2017 import oof_scores


def evaluate(d):
    y = (d["__share"] > 0.05).to_numpy().astype(np.int8)
    groups = d["__grp"].to_numpy()
    results = {}
    for name, select in m.REPRESENTATIONS.items():
        x = np.nan_to_num(d[select(d)].to_numpy(float), nan=0., posinf=0., neginf=0.)
        scores = oof_scores(x, y, groups)

        def ap(idx):
            idx = idx[np.isfinite(scores[idx])]
            if len(np.unique(y[idx])) < 2:
                return None
            return float(m.average_precision(y[idx], scores[idx]))

        values = [ap(idx) for _, idx in m.group_kfold(groups, 5)]
        valid = [v for v in values if v is not None]
        results[name] = dict(pooled=ap(np.arange(len(y))), folds=values,
                             mean=float(np.mean(valid)) if valid else None)
    return results


if __name__ == "__main__":
    data = pd.read_pickle(Path(m.CACHE_DEFAULT) / "train.pkl")
    output = Path(m.OUT_DIR) / "fold_analysis_2017.json"
    output.write_text(json.dumps(evaluate(data), ensure_ascii=False, indent=2), encoding="utf8")
