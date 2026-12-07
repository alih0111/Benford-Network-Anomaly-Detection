"""Leakage-aware, flow-level Benford + ML experiment implementation.

The module deliberately keeps source-file boundaries intact.  It builds
non-overlapping count windows, learns every fitted transformation only from
training folds, and supports the theory/raw/empirical-control ablations
described in the thesis.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
import re
from typing import Iterable, Iterator, Sequence

import joblib
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GroupKFold, StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .config import (
    BENFORD_THEORETICAL,
    FLOW_FIELD_ALIASES,
    FLOW_FIELDS,
    SUMMARY_STATISTICS,
    FlowExperimentConfig,
)


REPRESENTATIONS: tuple[str, ...] = (
    "baseline",
    "theoretical_benford",
    "raw_digit_control",
    "empirical_benign_control",
    "hybrid_theoretical",
    "hybrid_empirical",
)


class DataContractError(ValueError):
    """The input does not meet the fixed, thesis-level data contract."""


@dataclass
class WindowDataset:
    """Small window-level representation; raw flow rows are never retained."""

    metadata: pd.DataFrame
    base_features: np.ndarray
    digit_counts: np.ndarray  # (window, canonical field, two-significant-digit)
    base_feature_names: list[str]
    field_names: tuple[str, ...]

    @property
    def y(self) -> np.ndarray:
        return self.metadata["target"].to_numpy(dtype=int)

    @property
    def groups(self) -> np.ndarray:
        return self.metadata["source_file"].to_numpy(dtype=str)


@dataclass
class ExperimentResult:
    metrics: pd.DataFrame
    predictions: pd.DataFrame
    config: FlowExperimentConfig


def discover_csvs(directory: Path) -> list[Path]:
    paths = sorted(path for path in directory.rglob("*.csv") if path.is_file())
    if not paths:
        raise FileNotFoundError(f"No CSV file was found under: {directory}")
    return paths


def _header_key(value: object) -> str:
    return re.sub(r"[^a-z0-9]", "", str(value).strip().lower())


def _resolve_columns(columns: Iterable[object]) -> tuple[dict[str, str], str]:
    by_key = {_header_key(column): str(column) for column in columns}
    resolved: dict[str, str] = {}
    missing: list[str] = []
    for canonical, aliases in FLOW_FIELD_ALIASES.items():
        found = next((by_key.get(_header_key(alias)) for alias in aliases if _header_key(alias) in by_key), None)
        if found is None:
            missing.append(canonical)
        else:
            resolved[canonical] = found

    label = next((by_key[key] for key in ("label", "class", "target") if key in by_key), None)
    if missing or label is None:
        details = []
        if missing:
            details.append("missing flow fields: " + ", ".join(missing))
        if label is None:
            details.append("a Label/Class/Target column")
        raise DataContractError("Input data does not match the thesis contract; " + "; ".join(details))
    return resolved, label


def _attack_targets(labels: pd.Series) -> np.ndarray:
    """Map standard CIC labels to one attack class without treating null as attack."""

    values = labels.astype("string").str.strip().str.casefold()
    benign_values = {"benign", "normal", "valid", "0", "0.0"}
    if values.isna().any() or (values == "").any():
        raise DataContractError("The label column contains an empty value.")
    return (~values.isin(benign_values)).to_numpy(dtype=int)


def _canonicalize_chunk(chunk: pd.DataFrame) -> pd.DataFrame:
    resolved, label_column = _resolve_columns(chunk.columns)
    canonical = pd.DataFrame(index=chunk.index)
    for field, source_column in resolved.items():
        values = chunk[source_column].replace(["Infinity", "+Infinity", "-Infinity", "inf", "-inf"], np.nan)
        canonical[field] = pd.to_numeric(values, errors="coerce").replace([np.inf, -np.inf], np.nan)
    canonical["_target"] = _attack_targets(chunk[label_column])
    return canonical.reset_index(drop=True)


def _first_two_significant_digits(values: np.ndarray) -> np.ndarray:
    """Return 10..99 for finite, non-zero magnitudes; omit invalid values."""

    values = np.asarray(values, dtype=float)
    values = np.abs(values[np.isfinite(values) & (values != 0.0)])
    if values.size == 0:
        return np.empty(0, dtype=int)
    exponents = np.floor(np.log10(values)) - 1.0
    digits = np.floor(values / np.power(10.0, exponents)).astype(int)
    return np.clip(digits, 10, 99)


def _window_summary(
    frame: pd.DataFrame,
    source_file: str,
    window_index: int,
    source_start_row: int,
    config: FlowExperimentConfig,
) -> tuple[dict[str, object], np.ndarray, np.ndarray]:
    base_values: list[float] = []
    digit_counts = np.zeros((len(FLOW_FIELDS), 90), dtype=float)

    for field_index, field in enumerate(FLOW_FIELDS):
        values = frame[field].to_numpy(dtype=float)
        finite = values[np.isfinite(values)]
        if finite.size:
            base_values.extend(
                [
                    float(np.mean(finite)),
                    float(np.std(finite, ddof=0)),
                    float(np.median(finite)),
                    float(np.min(finite)),
                    float(np.max(finite)),
                    float(np.percentile(finite, 90)),
                ]
            )
        else:
            base_values.extend([np.nan] * len(SUMMARY_STATISTICS))

        digits = _first_two_significant_digits(values)
        if digits.size:
            digit_counts[field_index] = np.bincount(digits - 10, minlength=90)

    attack_share = float(frame["_target"].mean())
    metadata = {
        "source_file": source_file,
        "window_index": window_index,
        "source_start_row": source_start_row,
        "n_requests": int(len(frame)),
        "attack_share": attack_share,
        # Strictly greater than 5% is the thesis' selected flow-label rule.
        "target": int(attack_share > config.attack_share_threshold),
    }
    base_values.append(float(len(frame)))
    return metadata, np.asarray(base_values, dtype=float), digit_counts


def _source_windows(path: Path, config: FlowExperimentConfig) -> Iterator[tuple[dict[str, object], np.ndarray, np.ndarray]]:
    """Read one source in chunks without allowing a window to cross its boundary."""

    pending: pd.DataFrame | None = None
    source_row = 0
    window_index = 0
    for raw_chunk in pd.read_csv(path, chunksize=config.chunksize, low_memory=False):
        chunk = _canonicalize_chunk(raw_chunk)
        frame = chunk if pending is None else pd.concat([pending, chunk], ignore_index=True)
        complete_length = (len(frame) // config.window_size) * config.window_size
        for start in range(0, complete_length, config.window_size):
            window = frame.iloc[start : start + config.window_size]
            yield _window_summary(window, path.name, window_index, source_row + start, config)
            window_index += 1
        source_row += complete_length
        pending = frame.iloc[complete_length:].reset_index(drop=True)

    if pending is not None and len(pending) >= config.minimum_partial_window:
        yield _window_summary(pending, path.name, window_index, source_row, config)


def build_window_dataset(paths: Sequence[Path], config: FlowExperimentConfig) -> WindowDataset:
    """Build count windows independently for every CSV source file."""

    metadata_rows: list[dict[str, object]] = []
    base_rows: list[np.ndarray] = []
    digit_rows: list[np.ndarray] = []
    for path in paths:
        for metadata, base, digits in _source_windows(path, config):
            metadata_rows.append(metadata)
            base_rows.append(base)
            digit_rows.append(digits)
    if not metadata_rows:
        raise DataContractError("No usable window was created from the input files.")

    base_names = [
        f"base__{field}__{statistic}"
        for field in FLOW_FIELDS
        for statistic in SUMMARY_STATISTICS
    ] + ["base__n_requests"]
    return WindowDataset(
        metadata=pd.DataFrame(metadata_rows),
        base_features=np.vstack(base_rows),
        digit_counts=np.stack(digit_rows),
        base_feature_names=base_names,
        field_names=FLOW_FIELDS,
    )


def _distribution(counts: np.ndarray) -> np.ndarray:
    totals = counts.sum(axis=-1, keepdims=True)
    result = np.divide(counts, totals, out=np.full_like(counts, np.nan, dtype=float), where=totals > 0)
    return result


def _divergence_features(counts: np.ndarray, reference: np.ndarray, prefix: str) -> tuple[np.ndarray, list[str]]:
    """MAD, chi-square, KS, KL and JSD for every field in every window."""

    observed = _distribution(counts)
    reference = np.asarray(reference, dtype=float)
    eps = 1e-12
    rows: list[list[float]] = []
    for window in observed:
        row: list[float] = []
        for field_index, probabilities in enumerate(window):
            if not np.isfinite(probabilities).all():
                row.extend([np.nan] * 5)
                continue
            expected = reference[field_index]
            expected = expected / expected.sum()
            mixture = 0.5 * (probabilities + expected)
            mad = np.mean(np.abs(probabilities - expected))
            chi_square = np.sum((probabilities - expected) ** 2 / np.maximum(expected, eps))
            ks = np.max(np.abs(np.cumsum(probabilities) - np.cumsum(expected)))
            kl = np.sum(probabilities * np.log((probabilities + eps) / (expected + eps)))
            jsd = 0.5 * np.sum(probabilities * np.log((probabilities + eps) / (mixture + eps)))
            jsd += 0.5 * np.sum(expected * np.log((expected + eps) / (mixture + eps)))
            row.extend([float(mad), float(chi_square), float(ks), float(kl), float(jsd)])
        rows.append(row)
    metric_names = ("mad", "chi_square", "ks", "kl", "jsd")
    names = [f"{prefix}__{field}__{metric}" for field in FLOW_FIELDS for metric in metric_names]
    return np.asarray(rows, dtype=float), names


def _raw_digit_features(counts: np.ndarray) -> tuple[np.ndarray, list[str]]:
    distributions = _distribution(counts)
    matrix = distributions.reshape(len(distributions), -1)
    names = [
        f"raw_2digit__{field}__{digit}"
        for field in FLOW_FIELDS
        for digit in range(10, 100)
    ]
    return matrix, names


def fit_empirical_benign_reference(counts: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Estimate the two-digit reference from benign *training* windows only."""

    benign = counts[np.asarray(y, dtype=int) == 0]
    if benign.size == 0:
        raise DataContractError("A training fold has no benign window for the empirical reference.")
    reference_counts = benign.sum(axis=0)
    totals = reference_counts.sum(axis=1, keepdims=True)
    return np.divide(
        reference_counts,
        totals,
        out=np.tile(BENFORD_THEORETICAL, (len(FLOW_FIELDS), 1)),
        where=totals > 0,
    )


def feature_matrix(
    data: WindowDataset,
    representation: str,
    empirical_reference: np.ndarray | None = None,
) -> tuple[np.ndarray, list[str]]:
    """Return one pre-defined ablation representation, with stable feature names."""

    if representation not in REPRESENTATIONS:
        raise ValueError(f"Unknown representation: {representation}. Choose from {REPRESENTATIONS}.")
    theory, theory_names = _divergence_features(
        data.digit_counts, np.tile(BENFORD_THEORETICAL, (len(FLOW_FIELDS), 1)), "theory_2digit"
    )
    raw, raw_names = _raw_digit_features(data.digit_counts)
    empirical: np.ndarray | None = None
    empirical_names: list[str] = []
    if "empirical" in representation:
        if empirical_reference is None:
            raise ValueError("An empirical reference fitted on training data is required.")
        empirical, empirical_names = _divergence_features(data.digit_counts, empirical_reference, "empirical_2digit")

    if representation == "baseline":
        return data.base_features, data.base_feature_names
    if representation == "theoretical_benford":
        return theory, theory_names
    if representation == "raw_digit_control":
        return raw, raw_names
    if representation == "empirical_benign_control":
        assert empirical is not None
        return empirical, empirical_names
    if representation == "hybrid_theoretical":
        return np.hstack([data.base_features, theory]), data.base_feature_names + theory_names
    assert empirical is not None
    return np.hstack([data.base_features, empirical]), data.base_feature_names + empirical_names


def _make_estimator(config: FlowExperimentConfig) -> Pipeline:
    return Pipeline(
        steps=[
            ("impute", SimpleImputer(strategy="median", add_indicator=True)),
            ("scale", StandardScaler()),
            (
                "model",
                LogisticRegression(
                    class_weight="balanced",
                    max_iter=config.max_iter,
                    random_state=config.random_seed,
                ),
            ),
        ]
    )


def _make_splits(y: np.ndarray, groups: np.ndarray, requested_splits: int, seed: int) -> list[tuple[np.ndarray, np.ndarray]]:
    unique_groups = np.unique(groups)
    n_splits = min(requested_splits, len(unique_groups))
    if n_splits < 2:
        raise DataContractError("At least two independent source files are required for grouped evaluation.")
    try:
        splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        splits = list(splitter.split(np.zeros(len(y)), y, groups))
    except ValueError:
        splitter = GroupKFold(n_splits=n_splits)
        splits = list(splitter.split(np.zeros(len(y)), y, groups))
    return splits


def _fit_predict(
    data: WindowDataset,
    representation: str,
    train_indices: np.ndarray,
    test_indices: np.ndarray,
    config: FlowExperimentConfig,
) -> tuple[np.ndarray, Pipeline, np.ndarray | None, list[str]]:
    empirical_reference = None
    if "empirical" in representation:
        empirical_reference = fit_empirical_benign_reference(data.digit_counts[train_indices], data.y[train_indices])
    matrix, names = feature_matrix(data, representation, empirical_reference)
    model = _make_estimator(config)
    model.fit(matrix[train_indices], data.y[train_indices])
    scores = model.predict_proba(matrix[test_indices])[:, 1]
    return scores, model, empirical_reference, names


def _metrics(y_true: np.ndarray, scores: np.ndarray, predicted: np.ndarray, threshold: float | None = None) -> dict[str, float]:
    y_true = np.asarray(y_true, dtype=int)
    predicted = np.asarray(predicted, dtype=int)
    tn, fp, fn, tp = confusion_matrix(y_true, predicted, labels=[0, 1]).ravel()
    values = {
        "f1": float(f1_score(y_true, predicted, zero_division=0)),
        "precision": float(precision_score(y_true, predicted, zero_division=0)),
        "recall": float(recall_score(y_true, predicted, zero_division=0)),
        "fpr": float(fp / (fp + tn)) if (fp + tn) else float("nan"),
        "average_precision": float(average_precision_score(y_true, scores)) if len(np.unique(y_true)) == 2 else float("nan"),
        "roc_auc": float(roc_auc_score(y_true, scores)) if len(np.unique(y_true)) == 2 else float("nan"),
        "tn": float(tn),
        "fp": float(fp),
        "fn": float(fn),
        "tp": float(tp),
    }
    if threshold is not None:
        values["threshold"] = float(threshold)
    return values


def _select_threshold(y_true: np.ndarray, scores: np.ndarray) -> float:
    """Select F1 threshold from training-only predictions, with deterministic ties."""

    if len(np.unique(y_true)) < 2:
        return 0.5
    candidates = np.unique(np.concatenate([np.linspace(0.01, 0.99, 199), np.quantile(scores, np.linspace(0.01, 0.99, 99))]))
    best_threshold = 0.5
    best_f1 = -1.0
    for threshold in candidates:
        value = f1_score(y_true, scores >= threshold, zero_division=0)
        if value > best_f1 + 1e-12 or (np.isclose(value, best_f1) and threshold < best_threshold):
            best_f1 = float(value)
            best_threshold = float(threshold)
    return best_threshold


def _training_only_threshold(
    data: WindowDataset,
    representation: str,
    outer_train: np.ndarray,
    config: FlowExperimentConfig,
) -> tuple[float, str]:
    """Use inner grouped OOF scores; never observe an outer-test label."""

    local_y = data.y[outer_train]
    local_groups = data.groups[outer_train]
    try:
        splits = _make_splits(local_y, local_groups, config.inner_splits, config.random_seed)
        scores = np.full(len(outer_train), np.nan)
        for inner_train, inner_validation in splits:
            train_indices = outer_train[inner_train]
            validation_indices = outer_train[inner_validation]
            fold_scores, _, _, _ = _fit_predict(data, representation, train_indices, validation_indices, config)
            scores[inner_validation] = fold_scores
        valid = np.isfinite(scores)
        if valid.any() and len(np.unique(local_y[valid])) == 2:
            return _select_threshold(local_y[valid], scores[valid]), "inner_grouped_oof"
    except (DataContractError, ValueError):
        pass
    return 0.5, "default_0.5_insufficient_inner_groups"


def _cluster_bootstrap(
    predictions: pd.DataFrame,
    repetitions: int,
    seed: int,
) -> dict[str, float]:
    groups = predictions["source_file"].unique()
    if len(groups) < 2 or repetitions <= 0:
        return {"f1_ci_low": float("nan"), "f1_ci_high": float("nan"), "ap_ci_low": float("nan"), "ap_ci_high": float("nan")}
    rng = np.random.default_rng(seed)
    f1_values: list[float] = []
    ap_values: list[float] = []
    grouped = {group: frame for group, frame in predictions.groupby("source_file", sort=False)}
    for _ in range(repetitions):
        sample = pd.concat([grouped[group] for group in rng.choice(groups, size=len(groups), replace=True)], ignore_index=True)
        y = sample["target"].to_numpy(dtype=int)
        if len(np.unique(y)) < 2:
            continue
        f1_values.append(float(f1_score(y, sample["prediction"].to_numpy(dtype=int), zero_division=0)))
        ap_values.append(float(average_precision_score(y, sample["score"].to_numpy(dtype=float))))
    if not f1_values:
        return {"f1_ci_low": float("nan"), "f1_ci_high": float("nan"), "ap_ci_low": float("nan"), "ap_ci_high": float("nan")}
    return {
        "f1_ci_low": float(np.quantile(f1_values, 0.025)),
        "f1_ci_high": float(np.quantile(f1_values, 0.975)),
        "ap_ci_low": float(np.quantile(ap_values, 0.025)),
        "ap_ci_high": float(np.quantile(ap_values, 0.975)),
    }


def evaluate_representations(
    data: WindowDataset,
    representations: Sequence[str] = REPRESENTATIONS,
    config: FlowExperimentConfig = FlowExperimentConfig(),
) -> ExperimentResult:
    """Evaluate ablations with outer source-grouped folds and inner thresholds."""

    if len(np.unique(data.y)) != 2:
        raise DataContractError("Window labels must contain both benign and attack classes.")
    outer_splits = _make_splits(data.y, data.groups, config.n_splits, config.random_seed)
    metric_rows: list[dict[str, object]] = []
    prediction_frames: list[pd.DataFrame] = []

    for representation in representations:
        if representation not in REPRESENTATIONS:
            raise ValueError(f"Unknown representation: {representation}")
        oof_score = np.full(len(data.y), np.nan)
        oof_prediction = np.full(len(data.y), -1, dtype=int)
        oof_fold = np.full(len(data.y), -1, dtype=int)
        oof_threshold = np.full(len(data.y), np.nan)
        threshold_methods: list[str] = []

        for fold, (train_indices, test_indices) in enumerate(outer_splits):
            threshold, threshold_method = _training_only_threshold(data, representation, train_indices, config)
            scores, _, _, _ = _fit_predict(data, representation, train_indices, test_indices, config)
            predicted = (scores >= threshold).astype(int)
            oof_score[test_indices] = scores
            oof_prediction[test_indices] = predicted
            oof_fold[test_indices] = fold
            oof_threshold[test_indices] = threshold
            threshold_methods.append(threshold_method)

        frame = data.metadata.copy()
        frame["representation"] = representation
        frame["fold"] = oof_fold
        frame["score"] = oof_score
        frame["prediction"] = oof_prediction
        frame["threshold"] = oof_threshold
        frame["threshold_method"] = ";".join(sorted(set(threshold_methods)))
        if frame[["score", "prediction"]].isna().any().any() or (frame["prediction"] < 0).any():
            raise RuntimeError("At least one window did not receive an outer-fold prediction.")
        values = _metrics(data.y, oof_score, oof_prediction)
        values.update(_cluster_bootstrap(frame, config.bootstrap_repetitions, config.random_seed))
        metric_rows.append(
            {
                "dataset": "CICIDS2017_grouped_oof",
                "representation": representation,
                "n_windows": len(frame),
                "n_sources": frame["source_file"].nunique(),
                "mean_threshold": float(np.mean(oof_threshold)),
                "threshold_method": ";".join(sorted(set(threshold_methods))),
                **values,
            }
        )
        prediction_frames.append(frame)

    return ExperimentResult(pd.DataFrame(metric_rows), pd.concat(prediction_frames, ignore_index=True), config)


def transfer_evaluation(
    train: WindowDataset,
    external: WindowDataset,
    representation: str,
    threshold: float,
    config: FlowExperimentConfig = FlowExperimentConfig(),
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, object]]:
    """Fit once on all 2017 windows and predict an external dataset with no refit."""

    all_train = np.arange(len(train.y))
    all_external = np.arange(len(external.y))
    if set(train.field_names) != set(external.field_names):
        raise DataContractError("The external data does not satisfy the same canonical 15-field contract.")
    scores, model, reference, feature_names = _fit_predict(train, representation, all_train, all_train, config)
    # _fit_predict above provides a final fitted model. Rebuild external features with only
    # the reference learned from CICIDS2017; no external statistic is fitted.
    external_matrix, _ = feature_matrix(external, representation, reference)
    external_scores = model.predict_proba(external_matrix)[:, 1]
    external_prediction = (external_scores >= threshold).astype(int)
    frame = external.metadata.copy()
    frame["representation"] = representation
    frame["score"] = external_scores
    frame["prediction"] = external_prediction
    frame["threshold"] = threshold
    metrics = _metrics(external.y, external_scores, external_prediction, threshold)
    metrics.update(_cluster_bootstrap(frame, config.bootstrap_repetitions, config.random_seed))
    metrics_frame = pd.DataFrame(
        [
            {
                "dataset": "external_fixed_transfer",
                "representation": representation,
                "n_windows": len(frame),
                "n_sources": frame["source_file"].nunique(),
                **metrics,
            }
        ]
    )
    artifact = {
        "model": model,
        "representation": representation,
        "threshold": float(threshold),
        "empirical_reference": reference,
        "feature_names": feature_names,
        "config": asdict(config),
    }
    return metrics_frame, frame, artifact


def save_experiment(result: ExperimentResult, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    result.metrics.to_csv(output_dir / "grouped_oof_metrics.csv", index=False, encoding="utf-8-sig")
    result.predictions.to_csv(output_dir / "grouped_oof_predictions.csv", index=False, encoding="utf-8-sig")
    (output_dir / "experiment_config.json").write_text(
        json.dumps(asdict(result.config), ensure_ascii=False, indent=2), encoding="utf-8"
    )


def save_transfer(
    metrics: pd.DataFrame,
    predictions: pd.DataFrame,
    artifact: dict[str, object],
    output_dir: Path,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(output_dir / "external_transfer_metrics.csv", index=False, encoding="utf-8-sig")
    predictions.to_csv(output_dir / "external_transfer_predictions.csv", index=False, encoding="utf-8-sig")
    joblib.dump(artifact, output_dir / "fixed_transfer_model.joblib")
