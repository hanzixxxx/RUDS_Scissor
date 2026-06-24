"""Data loading and synthetic SDC dataset generation for RUDS-Scissor."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd


LABEL_CANDIDATES = ("label", "outcome", "unsafe", "is_unsafe", "test_outcome")
NON_FEATURE_COLUMNS = {
    "id",
    "name",
    "path",
    "file",
    "label",
    "outcome",
    "unsafe",
    "is_unsafe",
    "test_outcome",
}


def _sigmoid(values: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-values))


def _normalize_array(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    low = np.nanmin(values)
    high = np.nanmax(values)
    if not np.isfinite(low) or not np.isfinite(high) or np.isclose(low, high):
        return np.zeros_like(values, dtype=float)
    return (values - low) / (high - low)


def generate_synthetic_sdc_dataset(
    output_path: str | Path,
    n_samples: int = 1500,
    seed: int = 42,
) -> Path:
    """Generate a reproducible synthetic SDC dataset with structured risk logic."""

    if n_samples < 1500:
        n_samples = 1500

    rng = np.random.default_rng(seed)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    length = rng.gamma(shape=3.0, scale=95.0, size=n_samples) + 80.0
    direct_distance = length * rng.uniform(0.58, 0.98, size=n_samples)

    expected_turns = np.clip(length / 160.0, 0.2, 6.0)
    total_turns = rng.poisson(expected_turns) + rng.binomial(2, 0.25, size=n_samples)
    num_l_turns = rng.binomial(total_turns, 0.5)
    num_r_turns = total_turns - num_l_turns
    num_straight = np.maximum(1, rng.poisson(length / 120.0)).astype(int)

    turn_intensity = total_turns + rng.normal(0.0, 0.6, size=n_samples)
    total_angle = np.clip(total_turns * rng.normal(42.0, 14.0, size=n_samples) + rng.normal(25.0, 30.0, n_samples), 0.0, None)
    mean_angle = np.divide(total_angle, np.maximum(total_turns, 1)) + rng.normal(0.0, 3.0, n_samples)
    mean_angle = np.clip(mean_angle, 0.0, 120.0)
    median_angle = np.clip(mean_angle + rng.normal(0.0, 5.0, n_samples), 0.0, 120.0)
    std_angle = np.clip(np.sqrt(np.maximum(total_turns, 1)) * rng.uniform(2.0, 8.0, n_samples), 0.0, None)
    max_angle = np.clip(mean_angle + std_angle * rng.uniform(1.0, 2.8, n_samples), 0.0, 150.0)
    min_angle = np.clip(mean_angle - std_angle * rng.uniform(0.6, 1.6, n_samples), 0.0, None)

    sharpness = _normalize_array(total_angle) * 0.45 + _normalize_array(max_angle) * 0.35 + _normalize_array(turn_intensity) * 0.20
    min_radius = np.clip(95.0 - sharpness * 75.0 + rng.normal(0.0, 9.0, n_samples), 6.0, 140.0)
    mean_radius = np.clip(min_radius + rng.uniform(18.0, 95.0, n_samples), 12.0, 260.0)
    median_radius = np.clip(mean_radius + rng.normal(0.0, 12.0, n_samples), 12.0, 280.0)
    std_radius = np.clip(mean_radius * rng.uniform(0.08, 0.26, n_samples), 1.0, 70.0)
    max_radius = np.clip(mean_radius + std_radius * rng.uniform(1.0, 3.0, n_samples), 20.0, 360.0)

    geometry_risk = (
        0.22 * _normalize_array(length)
        + 0.18 * _normalize_array(total_turns)
        + 0.22 * _normalize_array(total_angle)
        + 0.16 * _normalize_array(max_angle)
        + 0.22 * (1.0 - _normalize_array(min_radius))
    )
    geometry_risk = np.clip(geometry_risk, 0.0, 1.0)

    max_lane_deviation = np.clip(0.15 + 2.5 * geometry_risk + rng.normal(0.0, 0.30, n_samples), 0.0, 4.5)
    min_ttc = np.clip(7.0 - 5.0 * geometry_risk + rng.normal(0.0, 0.75, n_samples), 0.05, 8.0)
    collision_risk = np.clip(0.08 + 0.78 * geometry_risk + rng.normal(0.0, 0.12, n_samples), 0.0, 1.0)

    severity_score = (
        0.35 * _normalize_array(max_lane_deviation)
        + 0.35 * (1.0 - _normalize_array(min_ttc))
        + 0.30 * collision_risk
    )
    severity_level = np.select(
        [severity_score < 0.28, severity_score < 0.50, severity_score < 0.72],
        [0, 1, 2],
        default=3,
    )

    execution_time = np.clip(
        12.0 + length * 0.08 + total_turns * 3.8 + severity_score * 18.0 + rng.normal(0.0, 5.0, n_samples),
        5.0,
        None,
    )

    unsafe_logit = (
        -3.00
        + 3.80 * geometry_risk
        + 3.00 * severity_score
        + 0.45 * _normalize_array(length)
        + 0.55 * collision_risk
        + rng.normal(0.0, 0.25, n_samples)
    )
    unsafe_probability = np.clip(_sigmoid(unsafe_logit), 0.02, 0.98)
    label = rng.binomial(1, unsafe_probability).astype(int)

    df = pd.DataFrame(
        {
            "direct_distance": direct_distance,
            "length": length,
            "num_l_turns": num_l_turns.astype(int),
            "num_r_turns": num_r_turns.astype(int),
            "num_straight": num_straight.astype(int),
            "total_angle": total_angle,
            "median_angle": median_angle,
            "std_angle": std_angle,
            "max_angle": max_angle,
            "min_angle": min_angle,
            "mean_angle": mean_angle,
            "median_radius": median_radius,
            "std_radius": std_radius,
            "max_radius": max_radius,
            "min_radius": min_radius,
            "mean_radius": mean_radius,
            "execution_time": execution_time,
            "max_lane_deviation": max_lane_deviation,
            "min_ttc": min_ttc,
            "collision_risk": collision_risk,
            "severity_level": severity_level.astype(int),
            "label": label,
        }
    )

    df.to_csv(output_path, index=False)
    return output_path


def find_label_column(df: pd.DataFrame, label_col: str | None = None) -> str:
    """Find a label column using explicit input or known SDC label names."""

    if label_col:
        if label_col not in df.columns:
            raise ValueError(f"Label column '{label_col}' was not found in the dataset.")
        return label_col

    lower_to_original = {column.lower(): column for column in df.columns}
    for candidate in LABEL_CANDIDATES:
        if candidate in lower_to_original:
            return lower_to_original[candidate]

    raise ValueError(
        "Could not infer the label column. Use --label-col with one of your CSV columns."
    )


def normalize_labels(values: Iterable[object]) -> pd.Series:
    """Convert common safe/unsafe and pass/fail encodings to 0/1 labels."""

    series = pd.Series(values).copy()
    if pd.api.types.is_bool_dtype(series):
        return series.astype(int)

    numeric = pd.to_numeric(series, errors="coerce")
    if numeric.notna().all():
        return (numeric.astype(float) > 0).astype(int)

    mapping = {
        "unsafe": 1,
        "fail": 1,
        "failed": 1,
        "failure": 1,
        "collision": 1,
        "crash": 1,
        "true": 1,
        "yes": 1,
        "1": 1,
        "safe": 0,
        "pass": 0,
        "passed": 0,
        "success": 0,
        "false": 0,
        "no": 0,
        "0": 0,
    }
    normalized = series.astype(str).str.strip().str.lower().map(mapping)
    if normalized.isna().any():
        bad_values = sorted(series[normalized.isna()].astype(str).unique().tolist())
        raise ValueError(f"Unsupported label values: {bad_values}")
    return normalized.astype(int)


def infer_feature_columns(df: pd.DataFrame, label_col: str) -> list[str]:
    """Infer numeric feature columns while excluding identifiers and labels."""

    excluded = {name.lower() for name in NON_FEATURE_COLUMNS}
    excluded.add(label_col.lower())
    feature_cols: list[str] = []

    for column in df.columns:
        if column.lower() in excluded:
            continue
        converted = pd.to_numeric(df[column], errors="coerce")
        if converted.notna().mean() >= 0.95:
            df[column] = converted.fillna(converted.median())
            feature_cols.append(column)

    if not feature_cols:
        raise ValueError("No numeric feature columns could be inferred from the dataset.")
    return feature_cols


def load_or_create_dataset(
    data_path: str | Path | None = None,
    label_col: str | None = None,
    seed: int = 42,
    synthetic_path: str | Path | None = None,
) -> tuple[pd.DataFrame, list[str], str, Path]:
    """Load a real CSV dataset, or create and load the default synthetic dataset."""

    if data_path is None:
        if synthetic_path is None:
            synthetic_path = Path(__file__).resolve().parent / "synthetic_sdc_dataset.csv"
        data_path = generate_synthetic_sdc_dataset(synthetic_path, seed=seed)
    else:
        data_path = Path(data_path)

    df = pd.read_csv(data_path)
    resolved_label_col = find_label_column(df, label_col)
    df[resolved_label_col] = normalize_labels(df[resolved_label_col])
    feature_cols = infer_feature_columns(df, resolved_label_col)
    return df, feature_cols, resolved_label_col, Path(data_path)
