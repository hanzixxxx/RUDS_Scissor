"""RUDS-Scissor test selection algorithms."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


DEFAULT_WEIGHTS = {
    "alpha": 0.30,
    "beta": 0.15,
    "gamma": 0.10,
    "theta": 0.15,
    "eta": 0.20,
    "kappa": 0.10,
    "delta": 0.05,
}

CANDIDATE_WEIGHTS = [
    {
        "name": "risk-oriented",
        "alpha": 0.45,
        "beta": 0.15,
        "gamma": 0.10,
        "theta": 0.10,
        "eta": 0.15,
        "kappa": 0.05,
        "delta": 0.05,
    },
    {
        "name": "severity-oriented",
        "alpha": 0.25,
        "beta": 0.15,
        "gamma": 0.10,
        "theta": 0.10,
        "eta": 0.30,
        "kappa": 0.05,
        "delta": 0.05,
    },
    {
        "name": "diversity-oriented",
        "alpha": 0.25,
        "beta": 0.10,
        "gamma": 0.10,
        "theta": 0.30,
        "eta": 0.15,
        "kappa": 0.10,
        "delta": 0.05,
    },
    {
        "name": "balanced",
        "alpha": 0.30,
        "beta": 0.15,
        "gamma": 0.10,
        "theta": 0.15,
        "eta": 0.20,
        "kappa": 0.10,
        "delta": 0.05,
    },
    {
        "name": "coverage-oriented",
        "alpha": 0.25,
        "beta": 0.10,
        "gamma": 0.10,
        "theta": 0.15,
        "eta": 0.15,
        "kappa": 0.25,
        "delta": 0.05,
    },
]


def normalize_series(series) -> pd.Series:
    """Normalize numeric values to [0, 1], returning zeros for constant inputs."""

    values = pd.Series(series, dtype="float64").replace([np.inf, -np.inf], np.nan)
    if values.isna().all():
        return pd.Series(np.zeros(len(values)), index=values.index, dtype=float)

    values = values.fillna(values.median())
    low = values.min()
    high = values.max()
    if np.isclose(low, high):
        return pd.Series(np.zeros(len(values)), index=values.index, dtype=float)
    return (values - low) / (high - low)


def _zero_scores(df: pd.DataFrame) -> pd.Series:
    return pd.Series(np.zeros(len(df)), index=df.index, dtype=float)


def compute_geometry_risk(df: pd.DataFrame) -> pd.Series:
    """Compute road geometry risk, gracefully skipping missing feature columns."""

    components: list[pd.Series] = []
    for column in ("length", "num_l_turns", "num_r_turns", "total_angle", "max_angle", "mean_angle"):
        if column in df.columns:
            components.append(normalize_series(df[column]))

    for column in ("min_radius", "mean_radius"):
        if column in df.columns:
            components.append(1.0 - normalize_series(df[column]))

    if not components:
        return _zero_scores(df)
    return normalize_series(pd.concat(components, axis=1).mean(axis=1))


def compute_uncertainty(p_unsafe) -> pd.Series:
    p = pd.Series(p_unsafe, dtype="float64").clip(0.0, 1.0)
    uncertainty = 1.0 - 2.0 * (p - 0.5).abs()
    return uncertainty.clip(0.0, 1.0)


def compute_severity(df: pd.DataFrame) -> pd.Series:
    components: list[pd.Series] = []
    if "max_lane_deviation" in df.columns:
        components.append(normalize_series(df["max_lane_deviation"]))
    if "min_ttc" in df.columns:
        components.append(1.0 - normalize_series(df["min_ttc"]))
    if "collision_risk" in df.columns:
        components.append(normalize_series(df["collision_risk"]))
    if "severity_level" in df.columns:
        components.append(normalize_series(df["severity_level"]))

    if not components:
        return compute_geometry_risk(df)
    return normalize_series(pd.concat(components, axis=1).mean(axis=1))


def compute_cost(df: pd.DataFrame) -> pd.Series:
    if "execution_time" in df.columns:
        return normalize_series(df["execution_time"])
    if "length" in df.columns:
        return normalize_series(df["length"])
    return _zero_scores(df)


def _bin_series(values: pd.Series, reverse: bool = False) -> pd.Series:
    normalized = normalize_series(values)
    if reverse:
        normalized = 1.0 - normalized
    bins = pd.cut(
        normalized,
        bins=[-0.001, 1.0 / 3.0, 2.0 / 3.0, 1.001],
        labels=["low", "medium", "high"],
    )
    return bins.astype(str).fillna("medium")


def compute_coverage_bins(df: pd.DataFrame) -> pd.Series:
    length_bin = _bin_series(df["length"]) if "length" in df.columns else pd.Series(["medium"] * len(df), index=df.index)
    angle_bin = (
        _bin_series(df["total_angle"]) if "total_angle" in df.columns else pd.Series(["medium"] * len(df), index=df.index)
    )

    if "num_l_turns" in df.columns or "num_r_turns" in df.columns:
        turns = pd.Series(np.zeros(len(df)), index=df.index, dtype=float)
        if "num_l_turns" in df.columns:
            turns = turns + pd.to_numeric(df["num_l_turns"], errors="coerce").fillna(0.0)
        if "num_r_turns" in df.columns:
            turns = turns + pd.to_numeric(df["num_r_turns"], errors="coerce").fillna(0.0)
        turns_bin = _bin_series(turns)
    else:
        turns_bin = pd.Series(["medium"] * len(df), index=df.index)

    radius_bin = (
        _bin_series(df["min_radius"], reverse=True)
        if "min_radius" in df.columns
        else pd.Series(["medium"] * len(df), index=df.index)
    )

    return (
        "length_"
        + length_bin.astype(str)
        + "_angle_"
        + angle_bin.astype(str)
        + "_turns_"
        + turns_bin.astype(str)
        + "_radius_"
        + radius_bin.astype(str)
    )


def compute_coverage_gain(candidate_key: str, selected_keys: set[str]) -> float:
    return 1.0 if candidate_key not in selected_keys else 0.2


def _normalized_feature_matrix(df: pd.DataFrame, feature_cols: list[str]) -> np.ndarray:
    if not feature_cols:
        return np.zeros((len(df), 1), dtype=float)
    matrix = df[feature_cols].apply(pd.to_numeric, errors="coerce")
    matrix = matrix.fillna(matrix.median()).fillna(0.0)
    normalized = matrix.apply(normalize_series, axis=0)
    return normalized.to_numpy(dtype=float)


def _effective_budget(n: int, budget: int | float) -> int:
    if budget <= 0:
        return 0
    return min(int(budget), n)


def greedy_ruds_select(
    df: pd.DataFrame,
    feature_cols: list[str],
    p_unsafe,
    budget: int,
    weights: dict[str, float] | None = None,
) -> list[int]:
    """Greedy RUDS selection with dynamic diversity and coverage gain."""

    n = len(df)
    budget = _effective_budget(n, budget)
    if budget == 0:
        return []

    weights = {**DEFAULT_WEIGHTS, **(weights or {})}
    risk = pd.Series(p_unsafe, dtype=float).clip(0.0, 1.0).reset_index(drop=True).to_numpy()
    geometry_risk = compute_geometry_risk(df).reset_index(drop=True).to_numpy()
    uncertainty = compute_uncertainty(risk).reset_index(drop=True).to_numpy()
    severity = compute_severity(df).reset_index(drop=True).to_numpy()
    cost = compute_cost(df).reset_index(drop=True).to_numpy()
    coverage_keys = compute_coverage_bins(df).reset_index(drop=True).to_numpy()
    feature_matrix = _normalized_feature_matrix(df.reset_index(drop=True), feature_cols)

    selected: list[int] = []
    selected_coverage: set[str] = set()
    remaining: set[int] = set(range(n))

    static_score = (
        weights["alpha"] * risk
        + weights["beta"] * geometry_risk
        + weights["gamma"] * uncertainty
        + weights["eta"] * severity
        - weights["delta"] * cost
    )

    for _ in range(budget):
        best_idx = None
        best_score = -np.inf

        if selected:
            selected_matrix = feature_matrix[selected]
        else:
            selected_matrix = None

        for candidate in remaining:
            if selected_matrix is None:
                diversity = 1.0
            else:
                distances = np.sqrt(np.sum((selected_matrix - feature_matrix[candidate]) ** 2, axis=1))
                diversity = float(distances.min()) if distances.size else 0.0

            coverage_gain = compute_coverage_gain(str(coverage_keys[candidate]), selected_coverage)
            score = (
                static_score[candidate]
                + weights["theta"] * diversity
                + weights["kappa"] * coverage_gain
            )

            if score > best_score:
                best_score = score
                best_idx = candidate

        if best_idx is None:
            break
        selected.append(best_idx)
        selected_coverage.add(str(coverage_keys[best_idx]))
        remaining.remove(best_idx)

    return selected


def baseline_select_by_risk(p_unsafe, budget: int) -> list[int]:
    p = np.asarray(p_unsafe, dtype=float)
    budget = _effective_budget(len(p), budget)
    if budget == 0:
        return []
    return np.argsort(-p)[:budget].astype(int).tolist()


def random_select(n: int, budget: int, seed: int = 42) -> list[int]:
    budget = _effective_budget(n, budget)
    if budget == 0:
        return []
    rng = np.random.default_rng(seed)
    return rng.choice(n, size=budget, replace=False).astype(int).tolist()


def severity_only_select(severity, budget: int) -> list[int]:
    values = np.asarray(severity, dtype=float)
    budget = _effective_budget(len(values), budget)
    if budget == 0:
        return []
    return np.argsort(-values)[:budget].astype(int).tolist()


def diversity_only_select(df: pd.DataFrame, feature_cols: list[str], budget: int) -> list[int]:
    n = len(df)
    budget = _effective_budget(n, budget)
    if budget == 0:
        return []

    X = _normalized_feature_matrix(df.reset_index(drop=True), feature_cols)
    center = X.mean(axis=0)
    first_idx = int(np.argmax(np.sqrt(np.sum((X - center) ** 2, axis=1))))
    selected = [first_idx]
    remaining: set[int] = set(range(n))
    remaining.remove(first_idx)

    while len(selected) < budget and remaining:
        selected_matrix = X[selected]
        best_idx = None
        best_distance = -np.inf
        for candidate in remaining:
            distances = np.sqrt(np.sum((selected_matrix - X[candidate]) ** 2, axis=1))
            min_distance = float(distances.min()) if distances.size else 0.0
            if min_distance > best_distance:
                best_distance = min_distance
                best_idx = candidate
        if best_idx is None:
            break
        selected.append(best_idx)
        remaining.remove(best_idx)
    return selected


@dataclass
class WeightSearchResult:
    weights: dict[str, float]
    objective: float


def search_best_weights(
    df_val: pd.DataFrame,
    feature_cols: list[str],
    p_val,
    y_val,
    candidate_weights: list[dict[str, float]] | None = None,
) -> dict[str, float]:
    """Search a small fixed set of weight configurations on the validation set."""

    try:
        from metrics import diversity_score, fault_per_cost, unsafe_recall

        candidates = candidate_weights or CANDIDATE_WEIGHTS
        n = len(df_val)
        if n == 0:
            return dict(DEFAULT_WEIGHTS)

        budget = max(1, int(round(0.3 * n)))
        X = _normalized_feature_matrix(df_val.reset_index(drop=True), feature_cols)
        cost = compute_cost(df_val).reset_index(drop=True).to_numpy()

        best = WeightSearchResult(weights=dict(DEFAULT_WEIGHTS), objective=-np.inf)
        for weights in candidates:
            selected = greedy_ruds_select(df_val, feature_cols, p_val, budget, weights)
            objective = (
                0.5 * unsafe_recall(y_val, selected)
                + 0.3 * fault_per_cost(y_val, cost, selected)
                + 0.2 * diversity_score(X, selected)
            )
            if objective > best.objective:
                best = WeightSearchResult(weights=dict(weights), objective=float(objective))

        best.weights.setdefault("name", "custom")
        return best.weights
    except Exception:
        fallback = dict(DEFAULT_WEIGHTS)
        fallback["name"] = "balanced-fallback"
        return fallback
