"""Model explainability helpers for RUDS-Scissor."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def compute_feature_importance(model, feature_cols: list[str]) -> pd.DataFrame:
    """Extract RandomForest importances or absolute LogisticRegression coefficients."""

    if hasattr(model, "feature_importances_"):
        values = np.asarray(model.feature_importances_, dtype=float)
    elif hasattr(model, "coef_"):
        coefficients = np.asarray(model.coef_, dtype=float)
        values = np.mean(np.abs(coefficients), axis=0)
    else:
        values = np.zeros(len(feature_cols), dtype=float)

    importance = pd.DataFrame({"feature": feature_cols, "importance": values})
    return importance.sort_values("importance", ascending=False).reset_index(drop=True)


def save_feature_importance(model, feature_cols: list[str], out_dir: str | Path) -> pd.DataFrame:
    """Save feature importance CSV and a top-15 bar chart."""

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    importance = compute_feature_importance(model, feature_cols)

    csv_path = out_dir / "feature_importance.csv"
    png_path = out_dir / "feature_importance.png"
    importance.to_csv(csv_path, index=False)

    top = importance.head(15).iloc[::-1]
    plt.figure(figsize=(9, 6))
    plt.barh(top["feature"], top["importance"], color="#4c78a8")
    plt.title("Top 15 Feature Importances")
    plt.xlabel("Importance")
    plt.ylabel("Feature")
    plt.tight_layout()
    plt.savefig(png_path, dpi=160)
    plt.close()

    return importance
