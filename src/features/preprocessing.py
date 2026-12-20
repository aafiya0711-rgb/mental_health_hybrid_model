"""Reusable scikit-learn preprocessing pipelines for supervised & unsupervised tasks."""

from typing import List

import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    FunctionTransformer,
    OneHotEncoder,
    OrdinalEncoder,
    StandardScaler,
)

from src.config import (
    ORDINAL_COLS,
    PLAIN_NUMERIC_COLS,
    SKEWED_NUMERIC_COLS,
    STRESS_ORDER,
    SUPERVISED_NOMINAL_COLS,
    UNSUPERVISED_CATEGORICAL_COLS,
    UNSUPERVISED_NUMERIC_COLS,
)


def _log1p_safe(values: np.ndarray) -> np.ndarray:
    """Clip negative values to 0 before applying log1p to keep inference safe."""
    arr = np.asarray(values, dtype=float)
    return np.log1p(np.clip(arr, a_min=0.0, a_max=None))


def build_supervised_preprocessor() -> ColumnTransformer:
    """Build ColumnTransformer for supervised Mental Health Score regression."""
    skew_pipeline = Pipeline(
        steps=[
            ("log_transform", FunctionTransformer(_log1p_safe, feature_names_out="one-to-one")),
            ("scale", StandardScaler()),
        ]
    )
    plain_numeric_pipeline = Pipeline(steps=[("scale", StandardScaler())])
    ordinal_pipeline = Pipeline(
        steps=[
            (
                "encode",
                OrdinalEncoder(
                    categories=[STRESS_ORDER],
                    handle_unknown="use_encoded_value",
                    unknown_value=-1,
                ),
            )
        ]
    )
    nominal_pipeline = Pipeline(
        steps=[("encode", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]
    )

    return ColumnTransformer(
        transformers=[
            ("skewed", skew_pipeline, SKEWED_NUMERIC_COLS),
            ("numeric", plain_numeric_pipeline, PLAIN_NUMERIC_COLS),
            ("ordinal", ordinal_pipeline, ORDINAL_COLS),
            ("nominal", nominal_pipeline, SUPERVISED_NOMINAL_COLS),
        ],
        verbose_feature_names_out=True,
    )


def build_unsupervised_preprocessor() -> ColumnTransformer:
    """Build ColumnTransformer for behavioral & stress clustering (no target leakage)."""
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), UNSUPERVISED_NUMERIC_COLS),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                UNSUPERVISED_CATEGORICAL_COLS,
            ),
        ],
        verbose_feature_names_out=True,
    )


def prettify_feature_names(raw_names: List[str]) -> List[str]:
    """Convert ColumnTransformer feature names into clean, human-readable labels for SHAP."""
    cleaned: List[str] = []
    prefixes = ("skewed__", "numeric__", "ordinal__", "nominal__", "num__", "cat__")
    for name in raw_names:
        for prefix in prefixes:
            if name.startswith(prefix):
                name = name[len(prefix):]
                break
        cleaned.append(name.replace("_", " "))
    return cleaned
