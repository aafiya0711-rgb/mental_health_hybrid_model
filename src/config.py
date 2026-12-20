"""Central configuration for the Hybrid Mental Health ML pipeline."""

from pathlib import Path
import os

# Base directories
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = Path(os.getenv("DATA_DIR", BASE_DIR / "data"))
ARTIFACTS_DIR = Path(os.getenv("ARTIFACTS_DIR", BASE_DIR / "artifacts"))

RAW_DATA_PATH = DATA_DIR / "student.csv"

# Artifact file paths
SUPERVISED_MODEL_PATH = ARTIFACTS_DIR / "supervised_model.joblib"
UNSUPERVISED_BUNDLE_PATH = ARTIFACTS_DIR / "unsupervised_bundle.joblib"
EXPLAINER_BUNDLE_PATH = ARTIFACTS_DIR / "explainer_bundle.joblib"
METADATA_PATH = ARTIFACTS_DIR / "metadata.json"
CLUSTER_PROFILES_PATH = ARTIFACTS_DIR / "cluster_profiles.csv"
CLUSTERED_DATA_PATH = ARTIFACTS_DIR / "student_with_clusters.csv"

# Target & feature definitions
TARGET_COL = "Mental_Health_Score"

SKEWED_NUMERIC_COLS = ["Study_Hours"]
PLAIN_NUMERIC_COLS = [
    "Age",
    "Avg_Daily_Usage_Hours",
    "Daily_Unlocks",
    "Physical_Activity_Hours",
    "Sleep_Hours_Per_Night",
]
NUMERIC_COLS = SKEWED_NUMERIC_COLS + PLAIN_NUMERIC_COLS

ORDINAL_COLS = ["Stress_Level"]
STRESS_ORDER = ["Low", "Medium", "High", "Very High"]
STRESS_MAP = {label: idx for idx, label in enumerate(STRESS_ORDER)}

# Supervised nominal features (includes Country grouped into top-N + "Other")
SUPERVISED_NOMINAL_COLS = [
    "Gender",
    "Country",
    "Academic_Level",
    "Most_Used_Platform",
    "Purpose_Of_Use",
]
SUPERVISED_FEATURES = SKEWED_NUMERIC_COLS + PLAIN_NUMERIC_COLS + ORDINAL_COLS + SUPERVISED_NOMINAL_COLS

# Unsupervised clustering features (behavior + stress, NO Mental_Health_Score leakage)
UNSUPERVISED_NUMERIC_COLS = [
    "Age",
    "Avg_Daily_Usage_Hours",
    "Daily_Unlocks",
    "Study_Hours",
    "Physical_Activity_Hours",
    "Sleep_Hours_Per_Night",
    "Stress_Level_Ordinal",
]
UNSUPERVISED_CATEGORICAL_COLS = [
    "Gender",
    "Academic_Level",
    "Most_Used_Platform",
    "Purpose_Of_Use",
]

# Required raw columns in student.csv
REQUIRED_COLUMNS = [
    "Age",
    "Gender",
    "Country",
    "Academic_Level",
    "Most_Used_Platform",
    "Purpose_Of_Use",
    "Avg_Daily_Usage_Hours",
    "Daily_Unlocks",
    "Study_Hours",
    "Physical_Activity_Hours",
    "Sleep_Hours_Per_Night",
    "Stress_Level",
    "Mental_Health_Score",
]

# Modeling & reproducibility parameters
RANDOM_STATE = 42
TEST_SIZE = 0.30
TOP_N_COUNTRIES = 10
N_CLUSTERS = 3
KMEANS_N_INIT = 20

# Hyperparameter search space for Random Forest tuning
RF_PARAM_DISTRIBUTIONS = {
    "regressor__n_estimators": [100, 200, 300],
    "regressor__max_depth": [5, 10, 15, None],
    "regressor__min_samples_split": [2, 5, 10],
    "regressor__min_samples_leaf": [1, 2, 4],
}
RF_RANDOM_SEARCH_ITER = 15
RF_CV_FOLDS = 5

# SHAP settings
SHAP_BACKGROUND_SAMPLE_SIZE = 200
SHAP_GLOBAL_SAMPLE_SIZE = 400
SCATTER_SAMPLE_SIZE = 1000
