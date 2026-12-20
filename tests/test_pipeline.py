"""Smoke tests for the modular Hybrid Mental Health ML pipeline."""

import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.ingestion import clean_dataset, get_top_countries, group_countries
from src.pipeline.predict import HybridMentalHealthPredictor, artifacts_exist
from src.pipeline.train import run_training_pipeline


def test_clean_dataset_clips_negative_activity():
    sample = pd.DataFrame(
        [
            {
                "Age": 21,
                "Gender": "Male",
                "Country": "India",
                "Academic_Level": "Undergraduate",
                "Most_Used_Platform": "Instagram",
                "Purpose_Of_Use": "Entertainment",
                "Avg_Daily_Usage_Hours": 5.0,
                "Daily_Unlocks": 150,
                "Study_Hours": 3.0,
                "Physical_Activity_Hours": -0.5,
                "Sleep_Hours_Per_Night": 6.5,
                "Stress_Level": "High",
                "Mental_Health_Score": 5.8,
            }
        ]
    )
    cleaned = clean_dataset(sample, is_training=True)
    assert cleaned.loc[0, "Physical_Activity_Hours"] == 0.0
    assert cleaned.loc[0, "Stress_Level_Ordinal"] == 2


def test_country_grouping_handles_unseen():
    top = get_top_countries(pd.Series(["India", "India", "USA", "Canada"]), top_n=2)
    grouped = group_countries(pd.Series(["India", "Atlantis"]), top)
    assert grouped.iloc[0] == "India"
    assert grouped.iloc[1] == "Other"


def test_end_to_end_training_and_prediction():
    if not artifacts_exist():
        run_training_pipeline()

    predictor = HybridMentalHealthPredictor()
    result = predictor.predict(
        {
            "Age": 21,
            "Gender": "Male",
            "Country": "UnseenCountry",
            "Academic_Level": "Undergraduate",
            "Most_Used_Platform": "Instagram",
            "Purpose_Of_Use": "Entertainment",
            "Avg_Daily_Usage_Hours": 6.5,
            "Daily_Unlocks": 210,
            "Study_Hours": 1.5,
            "Physical_Activity_Hours": 0.8,
            "Sleep_Hours_Per_Night": 5.2,
            "Stress_Level": "Very High",
        }
    )
    assert 0.0 <= result["predicted_score"] <= 10.0
    assert result["segment"]["cluster_id"] in {0, 1, 2}
    assert len(result["shap"]["top_contributions"]) == 10
    assert abs(result["shap"]["base_value"] + result["shap"]["shap_values"].sum() - result["predicted_score"]) < 0.5
