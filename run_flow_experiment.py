"""Command-line entry point for the thesis' flow-level experiment."""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path
import sys

import numpy as np
from sklearn.metrics import f1_score

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from thesis_benford.config import FlowExperimentConfig, default_cicids2017_dir
from thesis_benford.flow import (
    REPRESENTATIONS,
    build_window_dataset,
    discover_csvs,
    evaluate_representations,
    save_experiment,
    save_transfer,
    transfer_evaluation,
)


def _oof_threshold(result, representation: str) -> float:
    """Fit the fixed-transfer decision threshold from 2017 OOF predictions only."""

    frame = result.predictions.loc[result.predictions["representation"] == representation]
    if frame.empty:
        raise ValueError(f"The selected transfer representation was not evaluated: {representation}")
    y = frame["target"].to_numpy(dtype=int)
    scores = frame["score"].to_numpy(dtype=float)
    candidates = np.unique(np.concatenate([np.linspace(0.01, 0.99, 199), np.quantile(scores, np.linspace(0.01, 0.99, 99))]))
    best_threshold, best_f1 = 0.5, -1.0
    for threshold in candidates:
        current_f1 = f1_score(y, scores >= threshold, zero_division=0)
        if current_f1 > best_f1 + 1e-12 or (np.isclose(current_f1, best_f1) and threshold < best_threshold):
            best_threshold, best_f1 = float(threshold), float(current_f1)
    return best_threshold


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Leakage-aware reproduction of the thesis' CICIDS2017 flow-level experiment."
    )
    parser.add_argument("--train-dir", type=Path, default=default_cicids2017_dir(PROJECT_ROOT))
    parser.add_argument("--external-dir", type=Path, default=None, help="Optional CSE-CIC-IDS2018 CSV directory.")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "results" / "flow_experiment")
    parser.add_argument("--window-size", type=int, default=500)
    parser.add_argument("--partial-window-fraction", type=float, default=0.20)
    parser.add_argument("--attack-share-threshold", type=float, default=0.05)
    parser.add_argument("--n-splits", type=int, default=5)
    parser.add_argument("--inner-splits", type=int, default=3)
    parser.add_argument("--chunksize", type=int, default=100_000)
    parser.add_argument("--bootstrap-repetitions", type=int, default=2_000)
    parser.add_argument("--limit-files", type=int, default=None, help="Use only the first N CSVs; useful for a smoke test, not thesis results.")
    parser.add_argument("--representations", nargs="+", choices=REPRESENTATIONS, default=list(REPRESENTATIONS))
    parser.add_argument("--transfer-representation", choices=REPRESENTATIONS, default="hybrid_empirical")
    return parser


def main() -> int:
    args = _parser().parse_args()
    config = FlowExperimentConfig(
        window_size=args.window_size,
        partial_window_fraction=args.partial_window_fraction,
        attack_share_threshold=args.attack_share_threshold,
        n_splits=args.n_splits,
        inner_splits=args.inner_splits,
        chunksize=args.chunksize,
        bootstrap_repetitions=args.bootstrap_repetitions,
    )
    train_paths = discover_csvs(args.train_dir)
    if args.limit_files:
        train_paths = train_paths[: args.limit_files]
    print(f"Building {config.window_size}-flow windows from {len(train_paths)} training files …")
    train = build_window_dataset(train_paths, config)
    print(f"Created {len(train.metadata):,} windows from {train.metadata['source_file'].nunique()} independent sources.")
    result = evaluate_representations(train, args.representations, config)
    save_experiment(result, args.output_dir)
    print(result.metrics[["representation", "f1", "average_precision", "fpr", "mean_threshold"]].to_string(index=False))

    if args.external_dir is not None:
        if args.transfer_representation not in args.representations:
            raise ValueError("--transfer-representation must also appear in --representations.")
        external_paths = discover_csvs(args.external_dir)
        print(f"Building external windows from {len(external_paths)} files; no external fitting will occur …")
        external = build_window_dataset(external_paths, config)
        threshold = _oof_threshold(result, args.transfer_representation)
        metrics, predictions, artifact = transfer_evaluation(
            train, external, args.transfer_representation, threshold, config
        )
        save_transfer(metrics, predictions, artifact, args.output_dir)
        print("Fixed-transfer result")
        print(metrics.to_string(index=False))
    else:
        print("External transfer skipped: provide --external-dir for CSE-CIC-IDS2018.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
