"""Ablation study utilities for RUDS-Scissor."""

from __future__ import annotations

import pandas as pd

from metrics import (
    average_severity,
    cost_sum,
    coverage_ratio,
    diversity_score,
    fault_per_cost,
    precision_in_selected,
    unsafe_found,
    unsafe_recall,
    wasted_cost,
)
from ruds_selector import (
    DEFAULT_WEIGHTS,
    baseline_select_by_risk,
    compute_cost,
    compute_coverage_bins,
    compute_severity,
    greedy_ruds_select,
    _normalized_feature_matrix,
)


ABLATION_WEIGHTS = {
    "Risk + Geometry": {
        "alpha": 0.70,
        "beta": 0.30,
        "gamma": 0.00,
        "theta": 0.00,
        "eta": 0.00,
        "kappa": 0.00,
        "delta": 0.00,
    },
    "Risk + Geometry + Uncertainty": {
        "alpha": 0.60,
        "beta": 0.25,
        "gamma": 0.15,
        "theta": 0.00,
        "eta": 0.00,
        "kappa": 0.00,
        "delta": 0.00,
    },
    "Risk + Geometry + Uncertainty + Diversity": {
        "alpha": 0.45,
        "beta": 0.20,
        "gamma": 0.15,
        "theta": 0.20,
        "eta": 0.00,
        "kappa": 0.00,
        "delta": 0.00,
    },
    "Risk + Geometry + Uncertainty + Diversity + Severity": {
        "alpha": 0.35,
        "beta": 0.15,
        "gamma": 0.10,
        "theta": 0.15,
        "eta": 0.25,
        "kappa": 0.00,
        "delta": 0.00,
    },
    "Full RUDS-Scissor": DEFAULT_WEIGHTS,
}


def _evaluate_selection(method: str, selected_idx, df, feature_cols, y_true) -> dict[str, float | int | str]:
    severity = compute_severity(df).reset_index(drop=True).to_numpy()
    cost = compute_cost(df).reset_index(drop=True).to_numpy()
    coverage_keys = compute_coverage_bins(df).reset_index(drop=True).to_numpy()
    X = _normalized_feature_matrix(df.reset_index(drop=True), feature_cols)

    return {
        "method": method,
        "unsafe_found": unsafe_found(y_true, selected_idx),
        "unsafe_recall": unsafe_recall(y_true, selected_idx),
        "precision_in_selected": precision_in_selected(y_true, selected_idx),
        "diversity": diversity_score(X, selected_idx),
        "coverage_ratio": coverage_ratio(coverage_keys, selected_idx),
        "average_severity": average_severity(severity, selected_idx),
        "total_cost": cost_sum(cost, selected_idx),
        "fault_per_cost": fault_per_cost(y_true, cost, selected_idx),
        "wasted_cost": wasted_cost(y_true, cost, selected_idx),
    }


def run_ablation(df, feature_cols, p_unsafe, y_true, budget) -> pd.DataFrame:
    """Run progressive RUDS module ablations at a fixed selection budget."""

    rows = []
    rows.append(
        _evaluate_selection(
            "RiskOnly",
            baseline_select_by_risk(p_unsafe, budget),
            df,
            feature_cols,
            y_true,
        )
    )

    for method, weights in ABLATION_WEIGHTS.items():
        selected = greedy_ruds_select(df, feature_cols, p_unsafe, budget, weights)
        rows.append(_evaluate_selection(method, selected, df, feature_cols, y_true))

    return pd.DataFrame(rows)
