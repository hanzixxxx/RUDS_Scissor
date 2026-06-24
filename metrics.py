"""Evaluation metrics for SDC test selection experiments."""

from __future__ import annotations

import numpy as np


def _as_array(values) -> np.ndarray:
    return np.asarray(values)


def _selected(selected_idx) -> np.ndarray:
    return np.asarray(list(selected_idx), dtype=int)


def unsafe_found(y_true, selected_idx) -> int:
    y = _as_array(y_true).astype(int)
    idx = _selected(selected_idx)
    if idx.size == 0:
        return 0
    return int(y[idx].sum())


def unsafe_recall(y_true, selected_idx) -> float:
    y = _as_array(y_true).astype(int)
    total_unsafe = int(y.sum())
    if total_unsafe == 0:
        return 0.0
    return float(unsafe_found(y, selected_idx) / total_unsafe)


def precision_in_selected(y_true, selected_idx) -> float:
    idx = _selected(selected_idx)
    if idx.size == 0:
        return 0.0
    return float(unsafe_found(y_true, idx) / idx.size)


def diversity_score(X, selected_idx) -> float:
    idx = _selected(selected_idx)
    if idx.size < 2:
        return 0.0

    matrix = np.asarray(X, dtype=float)
    selected = matrix[idx]
    distances = []
    for i in range(len(selected)):
        diff = selected[i + 1 :] - selected[i]
        if diff.size:
            distances.extend(np.sqrt(np.sum(diff * diff, axis=1)).tolist())
    if not distances:
        return 0.0
    return float(np.mean(distances))


def cost_sum(cost, selected_idx) -> float:
    costs = _as_array(cost).astype(float)
    idx = _selected(selected_idx)
    if idx.size == 0:
        return 0.0
    return float(costs[idx].sum())


def fault_per_cost(y_true, cost, selected_idx) -> float:
    total_cost = cost_sum(cost, selected_idx)
    if total_cost <= 0:
        return 0.0
    return float(unsafe_found(y_true, selected_idx) / total_cost)


def severity_sum(severity, selected_idx) -> float:
    values = _as_array(severity).astype(float)
    idx = _selected(selected_idx)
    if idx.size == 0:
        return 0.0
    return float(values[idx].sum())


def average_severity(severity, selected_idx) -> float:
    idx = _selected(selected_idx)
    if idx.size == 0:
        return 0.0
    return float(severity_sum(severity, idx) / idx.size)


def coverage_ratio(coverage_keys, selected_idx) -> float:
    keys = _as_array(coverage_keys)
    all_keys = set(keys.tolist())
    if not all_keys:
        return 0.0
    idx = _selected(selected_idx)
    if idx.size == 0:
        return 0.0
    selected_keys = set(keys[idx].tolist())
    return float(len(selected_keys) / len(all_keys))


def wasted_cost(y_true, cost, selected_idx) -> float:
    y = _as_array(y_true).astype(int)
    costs = _as_array(cost).astype(float)
    idx = _selected(selected_idx)
    if idx.size == 0:
        return 0.0
    safe_idx = idx[y[idx] == 0]
    return float(costs[safe_idx].sum())
