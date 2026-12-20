"""Unified inference service combining regression, clustering, and SHAP explainability."""

import json
from pathlib import Path
from typing import Any, Dict

import joblib
import pandas as pd

from src.config import (
    ARTIFACTS_DIR,
    EXPLAINER_BUNDLE_PATH,
    METADATA_PATH,
    SUPERVISED_FEATURES,
    SUPERVISED_MODEL_PATH,
    UNSUPERVISED_BUNDLE_PATH,
)
from src.data.ingestion import clean_dataset, group_countries
from src.explainability.shap_explainer import ShapExplainerService
from src.models.unsupervised import assign_cluster


def artifacts_exist(artifacts_dir: Path = ARTIFACTS_DIR) -> bool:
    """Return True if all required trained artifacts are present on disk."""
    artifacts_dir = Path(artifacts_dir)
    required = [
        artifacts_dir / SUPERVISED_MODEL_PATH.name,
        artifacts_dir / UNSUPERVISED_BUNDLE_PATH.name,
        artifacts_dir / EXPLAINER_BUNDLE_PATH.name,
        artifacts_dir / METADATA_PATH.name,
    ]
    return all(p.exists() for p in required)


class HybridMentalHealthPredictor:
    """Loads persisted artifacts and returns unified prediction + cluster + SHAP."""

    def __init__(self, artifacts_dir: Path = ARTIFACTS_DIR) -> None:
        self.artifacts_dir = Path(artifacts_dir)
        if not artifacts_exist(self.artifacts_dir):
            raise FileNotFoundError(
                f"Model artifacts missing in '{self.artifacts_dir}'. "
                "Run `python -m src.pipeline.train` first."
            )

        self.supervised_model = joblib.load(self.artifacts_dir / SUPERVISED_MODEL_PATH.name)
        self.unsupervised_bundle = joblib.load(self.artifacts_dir / UNSUPERVISED_BUNDLE_PATH.name)
        self.explainer_bundle = joblib.load(self.artifacts_dir / EXPLAINER_BUNDLE_PATH.name)

        with (self.artifacts_dir / METADATA_PATH.name).open("r", encoding="utf-8") as f:
            self.metadata: Dict[str, Any] = json.load(f)

        self.top_countries = self.metadata["top_countries"]
        self.shap_service = ShapExplainerService(self.supervised_model, self.explainer_bundle)

    @staticmethod
    def categorize_score(score: float) -> Dict[str, str]:
        """Map a numeric 0–10 score to a status label and user-friendly message."""
        if score >= 7.0:
            return {
                "label": "Good",
                "level": "success",
                "message": "This profile is associated with a **good** predicted mental health score.",
            }
        if score >= 5.0:
            return {
                "label": "Moderate",
                "level": "warning",
                "message": "This profile is associated with a **moderate** predicted mental health score.",
            }
        return {
            "label": "Low / Needs Attention",
            "level": "error",
            "message": "This profile is associated with a **low** predicted mental health score.",
        }

    def predict(self, user_input: Dict[str, Any], top_k_shap: int = 10) -> Dict[str, Any]:
        """Run full hybrid inference for a single student profile."""
        raw_df = pd.DataFrame([user_input])
        cleaned_df = clean_dataset(raw_df, is_training=False)

        # Supervised input with grouped Country
        sup_df = cleaned_df.copy()
        sup_df["Country"] = group_countries(sup_df["Country"], self.top_countries)
        sup_df = sup_df[SUPERVISED_FEATURES]

        raw_score = float(self.supervised_model.predict(sup_df)[0])
        predicted_score = max(0.0, min(10.0, raw_score))
        score_status = self.categorize_score(predicted_score)

        # Unsupervised behavioral segment assignment
        segment = assign_cluster(self.unsupervised_bundle, cleaned_df)

        # SHAP local explanation
        shap_result = self.shap_service.explain_instance(sup_df, top_k=top_k_shap)

        return {
            "predicted_score": predicted_score,
            "score_status": score_status,
            "segment": segment,
            "shap": shap_result,
            "processed_input": sup_df,
        }
