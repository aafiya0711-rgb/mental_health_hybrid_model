"""End-to-end training orchestrator combining Supervised, Unsupervised & SHAP."""

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import joblib
from sklearn.model_selection import train_test_split

from src.config import (
    ARTIFACTS_DIR,
    CLUSTER_PROFILES_PATH,
    CLUSTERED_DATA_PATH,
    EXPLAINER_BUNDLE_PATH,
    METADATA_PATH,
    N_CLUSTERS,
    RANDOM_STATE,
    RAW_DATA_PATH,
    SUPERVISED_FEATURES,
    SUPERVISED_MODEL_PATH,
    TARGET_COL,
    TEST_SIZE,
    UNSUPERVISED_BUNDLE_PATH,
)
from src.data.ingestion import (
    extract_category_options,
    group_countries,
    load_and_prepare_data,
)
from src.explainability.shap_explainer import build_explainer_bundle
from src.models.supervised import train_and_select_supervised_model
from src.models.unsupervised import train_unsupervised_segmentation
from src.utils.logger import get_logger

logger = get_logger(__name__)


def run_training_pipeline(
    data_path: Path = RAW_DATA_PATH,
    artifacts_dir: Path = ARTIFACTS_DIR,
    n_clusters: int = N_CLUSTERS,
) -> dict:
    """Execute full hybrid ML training pipeline and persist all artifacts."""
    artifacts_dir = Path(artifacts_dir)
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    logger.info("=== Starting Hybrid Mental Health ML Training Pipeline ===")
    df, top_countries = load_and_prepare_data(data_path)

    # Save raw category options (before country grouping) for UI dropdowns
    category_options = extract_category_options(df, top_countries)

    # Group rare countries into 'Other' for supervised model
    df_supervised = df.copy()
    df_supervised["Country"] = group_countries(df_supervised["Country"], top_countries)

    X = df_supervised[SUPERVISED_FEATURES]
    y = df_supervised[TARGET_COL]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE
    )
    logger.info("Train/Test split -> Train: %d rows | Test: %d rows", len(X_train), len(X_test))

    # 1. Supervised regression training & model selection
    sup_result = train_and_select_supervised_model(X_train, y_train, X_test, y_test)

    # 2. Unsupervised behavioral segmentation (uses clean data, NO target leakage)
    unsup_bundle, profile_df, clustered_df = train_unsupervised_segmentation(
        df, n_clusters=n_clusters
    )

    # 3. SHAP explainability bundle (background + precomputed global importance)
    explainer_bundle = build_explainer_bundle(sup_result.best_pipeline, X_train)

    # Persist artifacts
    joblib.dump(sup_result.best_pipeline, artifacts_dir / SUPERVISED_MODEL_PATH.name)
    joblib.dump(unsup_bundle, artifacts_dir / UNSUPERVISED_BUNDLE_PATH.name)
    joblib.dump(explainer_bundle, artifacts_dir / EXPLAINER_BUNDLE_PATH.name)

    profile_df.to_csv(artifacts_dir / CLUSTER_PROFILES_PATH.name)
    clustered_df.to_csv(artifacts_dir / CLUSTERED_DATA_PATH.name, index=False)

    # Save test actuals vs predictions for residual/scatter plots in UI
    residuals_summary = {
        "y_test": [round(float(v), 3) for v in sup_result.test_actuals[:500]],
        "y_pred": [round(float(v), 3) for v in sup_result.test_predictions[:500]],
    }

    metadata = {
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset_rows": int(len(df)),
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "best_model_name": sup_result.best_model_name,
        "best_params": sup_result.best_params,
        "supervised_metrics": sup_result.metrics_table,
        "unsupervised_metrics": unsup_bundle["metrics"],
        "pca_explained_variance": unsup_bundle["pca_explained_variance"],
        "explainer_type": explainer_bundle["explainer_type"],
        "top_countries": top_countries,
        "category_options": category_options,
        "global_importance": explainer_bundle["global_importance"][:15],
        "cluster_labels_map": {
            str(k): v for k, v in unsup_bundle["cluster_labels_map"].items()
        },
        "residuals_sample": residuals_summary,
    }

    metadata_path = artifacts_dir / METADATA_PATH.name
    with metadata_path.open("w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    logger.info("Saved all artifacts successfully to %s", artifacts_dir)
    logger.info("=== Training Pipeline Complete ===")
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the Hybrid Mental Health ML Pipeline")
    parser.add_argument("--data-path", type=Path, default=RAW_DATA_PATH, help="Path to student.csv")
    parser.add_argument(
        "--artifacts-dir", type=Path, default=ARTIFACTS_DIR, help="Directory to store artifacts"
    )
    parser.add_argument("--n-clusters", type=int, default=N_CLUSTERS, help="Number of K-Means clusters")
    args = parser.parse_args()

    run_training_pipeline(
        data_path=args.data_path,
        artifacts_dir=args.artifacts_dir,
        n_clusters=args.n_clusters,
    )


if __name__ == "__main__":
    main()
