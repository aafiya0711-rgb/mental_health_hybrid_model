"""Supervised regression models for predicting continuous Mental Health Score."""

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import RandomizedSearchCV
from sklearn.pipeline import Pipeline

from src.config import (
    RANDOM_STATE,
    RF_CV_FOLDS,
    RF_PARAM_DISTRIBUTIONS,
    RF_RANDOM_SEARCH_ITER,
)
from src.features.preprocessing import build_supervised_preprocessor
from src.utils.logger import get_logger

logger = get_logger(__name__)


@dataclass
class SupervisedTrainingResult:
    """Container for best supervised pipeline and comparison metrics."""

    best_model_name: str
    best_pipeline: Pipeline
    metrics_table: List[Dict[str, object]]
    best_params: Dict[str, object]
    test_predictions: np.ndarray
    test_actuals: np.ndarray


def evaluate_regression(
    pipeline: Pipeline,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    model_name: str,
) -> Tuple[Dict[str, object], np.ndarray]:
    """Compute true train and test regression metrics (fixing the notebook typo)."""
    y_pred_train = pipeline.predict(X_train)
    y_pred_test = pipeline.predict(X_test)

    metrics = {
        "model": model_name,
        "train_r2": round(float(r2_score(y_train, y_pred_train)), 4),
        "test_r2": round(float(r2_score(y_test, y_pred_test)), 4),
        "mae": round(float(mean_absolute_error(y_test, y_pred_test)), 4),
        "rmse": round(float(np.sqrt(mean_squared_error(y_test, y_pred_test))), 4),
    }
    logger.info(
        "%s -> Test R2: %.4f | Train R2: %.4f | MAE: %.4f | RMSE: %.4f",
        model_name,
        metrics["test_r2"],
        metrics["train_r2"],
        metrics["mae"],
        metrics["rmse"],
    )
    return metrics, y_pred_test


def train_and_select_supervised_model(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> SupervisedTrainingResult:
    """Train Linear Regression, Default RF, and Tuned RF; pick the best tree-based model.

    Note: Between Default RF and Tuned RF (and Linear Regression), we pick the highest
    test R² model. If a tree-based model wins (expected), exact TreeSHAP is used;
    otherwise the SHAP module gracefully falls back to a model-agnostic explainer.
    """
    candidates: Dict[str, Tuple[Pipeline, Dict[str, object], np.ndarray]] = {}
    metrics_table: List[Dict[str, object]] = []

    # 1. Baseline Linear Regression
    lr_pipeline = Pipeline(
        steps=[
            ("preprocessor", build_supervised_preprocessor()),
            ("regressor", LinearRegression()),
        ]
    )
    lr_pipeline.fit(X_train, y_train)
    lr_metrics, lr_preds = evaluate_regression(
        lr_pipeline, X_train, y_train, X_test, y_test, "Linear Regression"
    )
    metrics_table.append(lr_metrics)
    candidates["Linear Regression"] = (lr_pipeline, {}, lr_preds)

    # 2. Random Forest (Default)
    rf_default = Pipeline(
        steps=[
            ("preprocessor", build_supervised_preprocessor()),
            ("regressor", RandomForestRegressor(random_state=RANDOM_STATE, n_jobs=-1)),
        ]
    )
    rf_default.fit(X_train, y_train)
    rf_default_metrics, rf_default_preds = evaluate_regression(
        rf_default, X_train, y_train, X_test, y_test, "Random Forest (Default)"
    )
    metrics_table.append(rf_default_metrics)
    candidates["Random Forest (Default)"] = (rf_default, {}, rf_default_preds)

    # 3. Random Forest (Tuned via RandomizedSearchCV)
    rf_search_base = Pipeline(
        steps=[
            ("preprocessor", build_supervised_preprocessor()),
            ("regressor", RandomForestRegressor(random_state=RANDOM_STATE, n_jobs=1)),
        ]
    )
    random_search = RandomizedSearchCV(
        estimator=rf_search_base,
        param_distributions=RF_PARAM_DISTRIBUTIONS,
        n_iter=RF_RANDOM_SEARCH_ITER,
        cv=RF_CV_FOLDS,
        scoring="r2",
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    random_search.fit(X_train, y_train)
    rf_tuned = random_search.best_estimator_
    rf_tuned_metrics, rf_tuned_preds = evaluate_regression(
        rf_tuned, X_train, y_train, X_test, y_test, "Random Forest (Tuned)"
    )
    metrics_table.append(rf_tuned_metrics)
    candidates["Random Forest (Tuned)"] = (rf_tuned, dict(random_search.best_params_), rf_tuned_preds)

    # Select best model by Test R2 (preferring Tuned if within 0.005 to reduce overfitting)
    best_entry = max(metrics_table, key=lambda m: m["test_r2"])
    best_name = str(best_entry["model"])
    if best_name == "Random Forest (Default)":
        gap = rf_default_metrics["test_r2"] - rf_tuned_metrics["test_r2"]
        if gap <= 0.005 and (
            (rf_default_metrics["train_r2"] - rf_default_metrics["test_r2"])
            > (rf_tuned_metrics["train_r2"] - rf_tuned_metrics["test_r2"])
        ):
            best_name = "Random Forest (Tuned)"
            logger.info("Preferring Tuned RF for better generalization (test R2 gap=%.4f)", gap)

    best_pipeline, best_params, best_preds = candidates[best_name]
    logger.info("Selected best supervised model: %s", best_name)

    return SupervisedTrainingResult(
        best_model_name=best_name,
        best_pipeline=best_pipeline,
        metrics_table=metrics_table,
        best_params={k: (None if v is None else v) for k, v in best_params.items()},
        test_predictions=best_preds,
        test_actuals=y_test.to_numpy(dtype=float),
    )
