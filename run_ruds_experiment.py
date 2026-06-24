"""Run the RUDS-Scissor experiment end to end."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from ablation import run_ablation
from data_utils import load_or_create_dataset
from explainability import save_feature_importance
from metrics import (
    average_severity,
    cost_sum,
    coverage_ratio,
    diversity_score,
    fault_per_cost,
    precision_in_selected,
    severity_sum,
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
    diversity_only_select,
    greedy_ruds_select,
    random_select,
    search_best_weights,
    severity_only_select,
    _normalized_feature_matrix,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run RUDS-Scissor experiments.")
    parser.add_argument("--data", type=Path, default=None, help="Optional CSV dataset path.")
    parser.add_argument("--label-col", type=str, default=None, help="Optional label column name.")
    parser.add_argument("--budget-ratios", nargs="+", type=float, default=[0.1, 0.2, 0.3, 0.4, 0.5])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-dir", type=Path, default=Path("experiments/ruds_scissor/outputs"))
    parser.add_argument("--model", choices=["rf", "lr"], default="rf")
    parser.add_argument("--adaptive-weights", action=argparse.BooleanOptionalAction, default=True)
    return parser.parse_args()


def make_model(model_name: str, seed: int):
    if model_name == "rf":
        return RandomForestClassifier(
            n_estimators=250,
            max_depth=None,
            min_samples_leaf=2,
            class_weight="balanced_subsample",
            random_state=seed,
            n_jobs=-1,
        )
    return LogisticRegression(
        max_iter=2000,
        class_weight="balanced",
        solver="lbfgs",
        random_state=seed,
    )


def get_probabilities(model, X: np.ndarray) -> np.ndarray:
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, 1]
    scores = model.decision_function(X)
    return 1.0 / (1.0 + np.exp(-scores))


def evaluate_model(model, X_test: np.ndarray, y_test: np.ndarray) -> dict[str, float]:
    p_test = get_probabilities(model, X_test)
    y_pred = (p_test >= 0.5).astype(int)
    try:
        auc = roc_auc_score(y_test, p_test)
    except ValueError:
        auc = 0.0
    return {
        "auc": float(auc),
        "f1": float(f1_score(y_test, y_pred, zero_division=0)),
        "precision": float(precision_score(y_test, y_pred, zero_division=0)),
        "recall": float(recall_score(y_test, y_pred, zero_division=0)),
    }


def evaluate_selection(method: str, budget_ratio: float, budget: int, selected_idx, df, feature_cols, y_true) -> dict:
    severity = compute_severity(df).reset_index(drop=True).to_numpy()
    cost = compute_cost(df).reset_index(drop=True).to_numpy()
    coverage_keys = compute_coverage_bins(df).reset_index(drop=True).to_numpy()
    X = _normalized_feature_matrix(df.reset_index(drop=True), feature_cols)

    return {
        "method": method,
        "budget_ratio": budget_ratio,
        "budget": budget,
        "unsafe_found": unsafe_found(y_true, selected_idx),
        "unsafe_recall": unsafe_recall(y_true, selected_idx),
        "precision_in_selected": precision_in_selected(y_true, selected_idx),
        "diversity": diversity_score(X, selected_idx),
        "coverage_ratio": coverage_ratio(coverage_keys, selected_idx),
        "severity_sum": severity_sum(severity, selected_idx),
        "average_severity": average_severity(severity, selected_idx),
        "total_cost": cost_sum(cost, selected_idx),
        "fault_per_cost": fault_per_cost(y_true, cost, selected_idx),
        "wasted_cost": wasted_cost(y_true, cost, selected_idx),
    }


def plot_metric(results: pd.DataFrame, metric: str, out_dir: Path) -> Path:
    path = out_dir / f"{metric}.png"
    pivot = results.pivot(index="budget_ratio", columns="method", values=metric).sort_index()

    plt.figure(figsize=(9, 5.5))
    for method in pivot.columns:
        plt.plot(pivot.index, pivot[method], marker="o", linewidth=2, label=method)
    plt.title(metric.replace("_", " ").title())
    plt.xlabel("Budget Ratio")
    plt.ylabel(metric.replace("_", " ").title())
    plt.grid(True, alpha=0.25)
    plt.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=160)
    plt.close()
    return path


def plot_ablation(ablation_results: pd.DataFrame, out_dir: Path) -> Path:
    path = out_dir / "ablation_comparison.png"
    methods = ablation_results["method"].tolist()
    x = np.arange(len(methods))
    width = 0.25

    plt.figure(figsize=(12, 6))
    plt.bar(x - width, ablation_results["unsafe_recall"], width, label="Unsafe Recall", color="#4c78a8")
    plt.bar(x, ablation_results["coverage_ratio"], width, label="Coverage Ratio", color="#f58518")
    plt.bar(x + width, ablation_results["average_severity"], width, label="Average Severity", color="#54a24b")
    plt.title("Ablation Study Comparison")
    plt.xlabel("Method")
    plt.ylabel("Score")
    plt.xticks(x, methods, rotation=25, ha="right")
    plt.ylim(bottom=0)
    plt.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=160)
    plt.close()
    return path


def train_validation_test_split(df: pd.DataFrame, label_col: str, seed: int):
    y = df[label_col].to_numpy(dtype=int)
    train_val_df, test_df = train_test_split(
        df,
        test_size=0.3,
        stratify=y,
        random_state=seed,
    )
    train_df, val_df = train_test_split(
        train_val_df,
        test_size=0.2,
        stratify=train_val_df[label_col].to_numpy(dtype=int),
        random_state=seed,
    )
    return train_df.reset_index(drop=True), val_df.reset_index(drop=True), test_df.reset_index(drop=True)


def required_artifacts(out_dir: Path) -> list[Path]:
    return [
        out_dir / "ruds_results.csv",
        out_dir / "ablation_results.csv",
        out_dir / "best_weights.json",
        out_dir / "unsafe_recall.png",
        out_dir / "fault_per_cost.png",
        out_dir / "diversity.png",
        out_dir / "coverage_ratio.png",
        out_dir / "average_severity.png",
        out_dir / "wasted_cost.png",
        out_dir / "feature_importance.png",
    ]


def main() -> None:
    args = parse_args()
    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    df, feature_cols, label_col, dataset_path = load_or_create_dataset(
        data_path=args.data,
        label_col=args.label_col,
        seed=args.seed,
    )

    train_df, val_df, test_df = train_validation_test_split(df, label_col, args.seed)
    X_train_raw = train_df[feature_cols].to_numpy(dtype=float)
    X_val_raw = val_df[feature_cols].to_numpy(dtype=float)
    X_test_raw = test_df[feature_cols].to_numpy(dtype=float)
    y_train = train_df[label_col].to_numpy(dtype=int)
    y_val = val_df[label_col].to_numpy(dtype=int)
    y_test = test_df[label_col].to_numpy(dtype=int)

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train_raw)
    X_val = scaler.transform(X_val_raw)
    X_test = scaler.transform(X_test_raw)

    model = make_model(args.model, args.seed)
    model.fit(X_train, y_train)

    p_val = get_probabilities(model, X_val)
    p_test = get_probabilities(model, X_test)
    model_metrics = evaluate_model(model, X_test, y_test)

    if args.adaptive_weights:
        best_weights = search_best_weights(val_df, feature_cols, p_val, y_val)
    else:
        best_weights = dict(DEFAULT_WEIGHTS)
        best_weights["name"] = "balanced"

    with (out_dir / "best_weights.json").open("w", encoding="utf-8") as fh:
        json.dump(best_weights, fh, indent=2)

    rows = []
    severity = compute_severity(test_df).reset_index(drop=True).to_numpy()
    for ratio in args.budget_ratios:
        budget = max(1, int(round(len(test_df) * ratio)))
        methods = {
            "Random": random_select(len(test_df), budget, seed=args.seed + int(ratio * 1000)),
            "RiskOnly": baseline_select_by_risk(p_test, budget),
            "SeverityOnly": severity_only_select(severity, budget),
            "DiversityOnly": diversity_only_select(test_df, feature_cols, budget),
            "RUDS-Scissor": greedy_ruds_select(test_df, feature_cols, p_test, budget, best_weights),
        }
        for method, selected in methods.items():
            rows.append(evaluate_selection(method, ratio, budget, selected, test_df, feature_cols, y_test))

    results = pd.DataFrame(rows)
    results_path = out_dir / "ruds_results.csv"
    results.to_csv(results_path, index=False)

    ablation_budget = max(1, int(round(len(test_df) * 0.3)))
    ablation_results = run_ablation(test_df, feature_cols, p_test, y_test, ablation_budget)
    ablation_path = out_dir / "ablation_results.csv"
    ablation_results.to_csv(ablation_path, index=False)

    generated_paths = [results_path, ablation_path, out_dir / "best_weights.json"]
    for metric in [
        "unsafe_recall",
        "fault_per_cost",
        "diversity",
        "coverage_ratio",
        "average_severity",
        "wasted_cost",
    ]:
        generated_paths.append(plot_metric(results, metric, out_dir))
    generated_paths.append(plot_ablation(ablation_results, out_dir))
    save_feature_importance(model, feature_cols, out_dir)
    generated_paths.extend([out_dir / "feature_importance.csv", out_dir / "feature_importance.png"])

    budget_03 = results[np.isclose(results["budget_ratio"], 0.3)]
    if budget_03.empty:
        closest_ratio = min(args.budget_ratios, key=lambda value: abs(value - 0.3))
        budget_03 = results[np.isclose(results["budget_ratio"], closest_ratio)]

    print("\nRUDS-Scissor experiment finished")
    print(f"Dataset path: {dataset_path}")
    print(f"Samples: {len(df)}")
    print(f"Feature count: {len(feature_cols)}")
    print(f"Unsafe ratio: {df[label_col].mean():.4f}")
    print(f"Model: {args.model}")
    print(
        "AUC / F1 / Precision / Recall: "
        f"{model_metrics['auc']:.4f} / {model_metrics['f1']:.4f} / "
        f"{model_metrics['precision']:.4f} / {model_metrics['recall']:.4f}"
    )
    print(f"Best weights: {json.dumps(best_weights, ensure_ascii=False)}")
    print("\nBudget=0.3 method comparison:")
    print(
        budget_03[
            [
                "method",
                "unsafe_found",
                "unsafe_recall",
                "precision_in_selected",
                "diversity",
                "coverage_ratio",
                "average_severity",
                "total_cost",
                "fault_per_cost",
                "wasted_cost",
            ]
        ].to_string(index=False)
    )

    print("\nResult files:")
    for path in sorted(set(generated_paths + required_artifacts(out_dir))):
        status = "OK" if path.exists() else "MISSING"
        print(f"[{status}] {path}")

    missing = [path for path in required_artifacts(out_dir) if not path.exists()]
    if missing:
        missing_text = "\n".join(str(path) for path in missing)
        raise FileNotFoundError(f"Missing required output files:\n{missing_text}")


if __name__ == "__main__":
    main()
