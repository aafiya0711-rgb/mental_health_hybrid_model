"""Unsupervised behavioral & stress segmentation using K-Means clustering."""

from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import (
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_score,
)

from src.config import (
    KMEANS_N_INIT,
    N_CLUSTERS,
    RANDOM_STATE,
    SCATTER_SAMPLE_SIZE,
    TARGET_COL,
    UNSUPERVISED_CATEGORICAL_COLS,
    UNSUPERVISED_NUMERIC_COLS,
)
from src.features.preprocessing import build_unsupervised_preprocessor
from src.utils.logger import get_logger

logger = get_logger(__name__)

PROFILE_COLS = [
    "Age",
    "Avg_Daily_Usage_Hours",
    "Daily_Unlocks",
    "Study_Hours",
    "Physical_Activity_Hours",
    "Sleep_Hours_Per_Night",
    TARGET_COL,
    "Stress_Level_Ordinal",
]

SEGMENT_TEMPLATES = [
    {
        "name": "High-Risk Digital Overload",
        "risk_level": "High Risk",
        "color": "#e74c3c",
        "description": (
            "Characterized by heavy daily social media usage, frequent phone unlocks, "
            "elevated stress levels, shorter sleep duration, and reduced study time."
        ),
        "recommendation": (
            "Prioritize digital detox windows, aim for 7+ hours of sleep, "
            "and gradually reduce daily unlocks using app timers."
        ),
    },
    {
        "name": "Moderate / Transitional Users",
        "risk_level": "Moderate Risk",
        "color": "#f39c12",
        "description": (
            "Shows balanced-to-moderate screen time, average stress, and typical sleep "
            "and study habits — small routine shifts can meaningfully improve well-being."
        ),
        "recommendation": (
            "Maintain consistent sleep schedules, add 20–30 minutes of daily physical activity, "
            "and keep entertainment scrolling structured."
        ),
    },
    {
        "name": "Balanced & Resilient Students",
        "risk_level": "Low Risk",
        "color": "#2ecc71",
        "description": (
            "Displays lower social media usage, fewer phone unlocks, stronger sleep "
            "and study routines, and lower perceived stress levels."
        ),
        "recommendation": (
            "Keep up these healthy digital and lifestyle habits while checking in "
            "during high-pressure exam weeks."
        ),
    },
]


def _build_cluster_label_map(profile: pd.DataFrame) -> Dict[int, Dict[str, str]]:
    """Assign semantic names deterministically by sorting clusters on avg Mental Health Score."""
    ranked_clusters = profile[TARGET_COL].sort_values(ascending=True).index.tolist()
    label_map: Dict[int, Dict[str, str]] = {}
    for rank, cluster_id in enumerate(ranked_clusters):
        template = SEGMENT_TEMPLATES[min(rank, len(SEGMENT_TEMPLATES) - 1)]
        label_map[int(cluster_id)] = dict(template)
    return label_map


def _compute_categorical_distributions(df: pd.DataFrame) -> Dict[str, Dict[str, Dict[str, float]]]:
    """Compute normalized crosstabs for categorical columns by cluster."""
    distributions: Dict[str, Dict[str, Dict[str, float]]] = {}
    cols = UNSUPERVISED_CATEGORICAL_COLS + ["Stress_Level"]
    for col in cols:
        if col in df.columns:
            ct = pd.crosstab(df["Cluster"], df[col], normalize="index").round(3)
            distributions[col] = {
                str(cluster_id): {str(k): float(v) for k, v in row.items()}
                for cluster_id, row in ct.to_dict(orient="index").items()
            }
    return distributions


def train_unsupervised_segmentation(
    df: pd.DataFrame,
    n_clusters: int = N_CLUSTERS,
) -> Tuple[dict, pd.DataFrame, pd.DataFrame]:
    """Fit preprocessing + K-Means + 2D PCA on behavioral & stress features only."""
    clustering_features = UNSUPERVISED_NUMERIC_COLS + UNSUPERVISED_CATEGORICAL_COLS
    X_unsup = df[clustering_features].copy()

    preprocessor = build_unsupervised_preprocessor()
    X_processed = preprocessor.fit_transform(X_unsup)

    kmeans = KMeans(
        n_clusters=n_clusters,
        random_state=RANDOM_STATE,
        n_init=KMEANS_N_INIT,
    )
    labels = kmeans.fit_predict(X_processed)

    clustered_df = df.copy()
    clustered_df["Cluster"] = labels

    # Validation metrics
    sil = float(silhouette_score(X_processed, labels))
    ch = float(calinski_harabasz_score(X_processed, labels))
    db = float(davies_bouldin_score(X_processed, labels))
    metrics = {
        "n_clusters": int(n_clusters),
        "silhouette_score": round(sil, 4),
        "calinski_harabasz_score": round(ch, 2),
        "davies_bouldin_score": round(db, 4),
        "cluster_counts": {
            str(int(k)): int(v) for k, v in clustered_df["Cluster"].value_counts().sort_index().items()
        },
    }
    logger.info(
        "K-Means (k=%d) -> Silhouette: %.3f | Calinski-Harabasz: %.1f | Davies-Bouldin: %.3f",
        n_clusters,
        sil,
        ch,
        db,
    )

    # Cluster profiles & deterministic semantic naming
    profile = clustered_df.groupby("Cluster")[PROFILE_COLS].mean().round(2)
    cluster_labels_map = _build_cluster_label_map(profile)
    profile["Segment_Name"] = [cluster_labels_map[int(idx)]["name"] for idx in profile.index]
    profile["Count"] = clustered_df["Cluster"].value_counts().sort_index().values

    clustered_df["Segment_Name"] = clustered_df["Cluster"].map(
        lambda cid: cluster_labels_map[int(cid)]["name"]
    )

    # 2D PCA for cohort visualization (shows any new user inside the cluster map!)
    pca = PCA(n_components=2, random_state=RANDOM_STATE)
    coords_2d = pca.fit_transform(X_processed)
    pca_explained = [round(float(v), 4) for v in pca.explained_variance_ratio_]

    rng = np.random.default_rng(RANDOM_STATE)
    sample_size = min(SCATTER_SAMPLE_SIZE, len(clustered_df))
    sample_idx = rng.choice(len(clustered_df), size=sample_size, replace=False)

    scatter_sample = pd.DataFrame(
        {
            "PC1": coords_2d[sample_idx, 0],
            "PC2": coords_2d[sample_idx, 1],
            "Cluster": labels[sample_idx].astype(int),
            "Segment_Name": [cluster_labels_map[int(c)]["name"] for c in labels[sample_idx]],
            "Avg_Daily_Usage_Hours": clustered_df.iloc[sample_idx]["Avg_Daily_Usage_Hours"].values,
            "Sleep_Hours_Per_Night": clustered_df.iloc[sample_idx]["Sleep_Hours_Per_Night"].values,
            "Study_Hours": clustered_df.iloc[sample_idx]["Study_Hours"].values,
            "Mental_Health_Score": clustered_df.iloc[sample_idx][TARGET_COL].values,
            "Stress_Level": clustered_df.iloc[sample_idx]["Stress_Level"].values,
        }
    )

    bundle = {
        "preprocessor": preprocessor,
        "kmeans": kmeans,
        "pca": pca,
        "pca_explained_variance": pca_explained,
        "clustering_features": clustering_features,
        "cluster_labels_map": cluster_labels_map,
        "cluster_profiles": profile.reset_index(),
        "metrics": metrics,
        "categorical_distributions": _compute_categorical_distributions(clustered_df),
        "scatter_sample": scatter_sample,
    }

    return bundle, profile, clustered_df


def assign_cluster(bundle: dict, input_df: pd.DataFrame) -> dict:
    """Assign a single user input row to its behavioral cluster and 2D PCA coordinates."""
    features: List[str] = bundle["clustering_features"]
    X_proc = bundle["preprocessor"].transform(input_df[features])
    cluster_id = int(bundle["kmeans"].predict(X_proc)[0])
    pca_coords = bundle["pca"].transform(X_proc)[0]
    info = bundle["cluster_labels_map"][cluster_id]

    profiles_df: pd.DataFrame = bundle["cluster_profiles"]
    row = profiles_df[profiles_df["Cluster"] == cluster_id].iloc[0]

    return {
        "cluster_id": cluster_id,
        "segment_name": info["name"],
        "risk_level": info["risk_level"],
        "color": info["color"],
        "description": info["description"],
        "recommendation": info["recommendation"],
        "pca_x": float(pca_coords[0]),
        "pca_y": float(pca_coords[1]),
        "cluster_avg_score": float(row[TARGET_COL]),
        "cluster_avg_usage": float(row["Avg_Daily_Usage_Hours"]),
        "cluster_avg_sleep": float(row["Sleep_Hours_Per_Night"]),
        "cluster_avg_study": float(row["Study_Hours"]),
        "cluster_avg_activity": float(row["Physical_Activity_Hours"]),
        "cluster_avg_unlocks": float(row["Daily_Unlocks"]),
    }
