"""SHAP explainability for the supervised Mental Health Score pipeline.

Supports exact TreeSHAP for RandomForestRegressor and LinearExplainer as a fallback
for LinearRegression, with prettified feature names and both local (per-student) and
precomputed global explanations.
"""

from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
import shap
from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import Pipeline

from src.config import (
    RANDOM_STATE,
    SHAP_BACKGROUND_SAMPLE_SIZE,
    SHAP_GLOBAL_SAMPLE_SIZE,
)
from src.features.preprocessing import prettify_feature_names
from src.utils.logger import get_logger

logger = get_logger(__name__)


def _transform_with_names(pipeline: Pipeline, X: pd.DataFrame) -> Tuple[np.ndarray, List[str], List[str]]:
    """Transform raw input DataFrame through the pipeline's preprocessor."""
    preprocessor = pipeline.named_steps["preprocessor"]
    X_trans = np.asarray(preprocessor.transform(X), dtype=float)
    raw_names = list(preprocessor.get_feature_names_out())
    pretty_names = prettify_feature_names(raw_names)
    return X_trans, raw_names, pretty_names


def _create_explainer(model: Any, background_matrix: np.ndarray) -> Tuple[Any, str]:
    """Create the appropriate SHAP explainer for the fitted estimator."""
    if isinstance(model, RandomForestRegressor) or hasattr(model, "estimators_"):
        explainer = shap.TreeExplainer(model)
        return explainer, "tree"

    explainer = shap.LinearExplainer(model, background_matrix)
    return explainer, "linear"


def _extract_expected_value(explainer: Any) -> float:
    """Safely convert SHAP explainer expected_value to a Python float."""
    val = explainer.expected_value
    arr = np.asarray(val, dtype=float).reshape(-1)
    return float(arr[0])


def _extract_shap_matrix(explainer: Any, X_trans: np.ndarray) -> np.ndarray:
    """Return SHAP values as a 2D float numpy array `(n_samples, n_features)`."""
    values = explainer.shap_values(X_trans)
    arr = np.asarray(values, dtype=float)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    return arr


def build_explainer_bundle(pipeline: Pipeline, X_train: pd.DataFrame) -> Dict[str, Any]:
    """Precompute SHAP background data and global explanations from training data."""
    rng = np.random.default_rng(RANDOM_STATE)
    n_total = len(X_train)

    bg_n = min(SHAP_BACKGROUND_SAMPLE_SIZE, n_total)
    bg_idx = rng.choice(n_total, size=bg_n, replace=False)
    X_bg = X_train.iloc[bg_idx]

    gl_n = min(SHAP_GLOBAL_SAMPLE_SIZE, n_total)
    gl_idx = rng.choice(n_total, size=gl_n, replace=False)
    X_global = X_train.iloc[gl_idx]

    bg_matrix, raw_names, pretty_names = _transform_with_names(pipeline, X_bg)
    global_matrix, _, _ = _transform_with_names(pipeline, X_global)

    regressor = pipeline.named_steps["regressor"]
    explainer, explainer_type = _create_explainer(regressor, bg_matrix)
    expected_value = _extract_expected_value(explainer)

    logger.info("Computing global SHAP values (%s explainer) on %d samples...", explainer_type, gl_n)
    global_shap_values = _extract_shap_matrix(explainer, global_matrix)

    mean_abs = np.mean(np.abs(global_shap_values), axis=0)
    global_importance = sorted(
        [
            {"feature": name, "mean_abs_shap": round(float(val), 4)}
            for name, val in zip(pretty_names, mean_abs)
        ],
        key=lambda item: item["mean_abs_shap"],
        reverse=True,
    )

    return {
        "explainer_type": explainer_type,
        "raw_feature_names": raw_names,
        "feature_names": pretty_names,
        "background_matrix": bg_matrix,
        "global_features_matrix": global_matrix,
        "global_shap_values": global_shap_values,
        "global_importance": global_importance,
        "expected_value": expected_value,
    }


def _build_display_values(input_row: pd.Series, raw_feature_names: List[str]) -> List[str]:
    """Build readable feature values for each transformed feature column."""
    display: List[str] = []
    for raw in raw_feature_names:
        parts = raw.split("__", 1)
        group = parts[0] if len(parts) == 2 else ""
        col_part = parts[1] if len(parts) == 2 else raw

        if group == "nominal":
            # One-hot encoded column: "<Column>_<Category>"
            matched = False
            for col in input_row.index:
                prefix = f"{col}_"
                if col_part.startswith(prefix):
                    category = col_part[len(prefix):]
                    is_active = str(input_row[col]) == category
                    display.append("Yes" if is_active else "No")
                    matched = True
                    break
            if not matched:
                display.append("")
        elif col_part in input_row.index:
            val = input_row[col_part]
            if isinstance(val, (float, np.floating)):
                display.append(f"{float(val):.1f}")
            else:
                display.append(str(val))
        else:
            display.append("")
    return display


class ShapExplainerService:
    """Runtime service that computes local SHAP explanations quickly for Streamlit."""

    def __init__(self, pipeline: Pipeline, explainer_bundle: Dict[str, Any]) -> None:
        self.pipeline = pipeline
        self.bundle = explainer_bundle
        self.feature_names: List[str] = explainer_bundle["feature_names"]
        self.raw_feature_names: List[str] = explainer_bundle["raw_feature_names"]
        self.explainer, self.explainer_type = _create_explainer(
            pipeline.named_steps["regressor"],
            explainer_bundle["background_matrix"],
        )
        self.expected_value = _extract_expected_value(self.explainer)

    def explain_instance(self, input_df: pd.DataFrame, top_k: int = 10) -> Dict[str, Any]:
        """Compute local SHAP attribution for the first row of `input_df`."""
        row = input_df.iloc[0]
        X_trans, _, _ = _transform_with_names(self.pipeline, input_df.iloc[[0]])
        shap_vals = _extract_shap_matrix(self.explainer, X_trans)[0]
        display_vals = _build_display_values(row, self.raw_feature_names)

        contributions = [
            {
                "feature": fname,
                "value": dval,
                "shap_value": float(sval),
                "abs_shap": float(abs(sval)),
                "direction": "Increases Score" if sval >= 0 else "Decreases Score",
            }
            for fname, dval, sval in zip(self.feature_names, display_vals, shap_vals)
        ]
        contributions.sort(key=lambda item: item["abs_shap"], reverse=True)

        explanation = shap.Explanation(
            values=shap_vals,
            base_values=self.expected_value,
            data=np.asarray(display_vals, dtype=object),
            feature_names=self.feature_names,
        )

        return {
            "base_value": self.expected_value,
            "shap_values": shap_vals,
            "feature_names": self.feature_names,
            "display_values": display_vals,
            "explanation": explanation,
            "top_contributions": contributions[:top_k],
            "all_contributions": contributions,
        }
