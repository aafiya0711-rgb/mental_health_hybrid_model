"""Reusable Matplotlib/SHAP chart builders (headless-safe for Docker)."""

from typing import Dict, List, Optional, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap

plt.rcParams.update({"figure.facecolor": "white", "axes.facecolor": "#fafafa"})


def plot_shap_waterfall(explanation: shap.Explanation, max_display: int = 10) -> plt.Figure:
    """Render a local SHAP waterfall plot for a single student's prediction."""
    plt.close("all")
    fig = plt.figure(figsize=(8.5, 5.2))
    shap.plots.waterfall(explanation, max_display=max_display, show=False)
    fig = plt.gcf()
    fig.tight_layout()
    return fig


def plot_shap_beeswarm(
    shap_values: np.ndarray,
    feature_matrix: np.ndarray,
    feature_names: List[str],
    max_display: int = 12,
) -> plt.Figure:
    """Render a global SHAP summary beeswarm plot."""
    plt.close("all")
    fig = plt.figure(figsize=(9, 5.5))
    shap.summary_plot(
        shap_values,
        feature_matrix,
        feature_names=feature_names,
        max_display=max_display,
        show=False,
    )
    fig = plt.gcf()
    fig.tight_layout()
    return fig


def plot_global_importance_bar(importance_list: List[Dict[str, object]], top_n: int = 12) -> plt.Figure:
    """Render horizontal bar chart of mean |SHAP| feature importance."""
    items = importance_list[:top_n][::-1]
    labels = [str(item["feature"]) for item in items]
    values = [float(item["mean_abs_shap"]) for item in items]

    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    bars = ax.barh(labels, values, color="#3b82f6", edgecolor="none", alpha=0.9)
    ax.set_xlabel("Mean |SHAP value| (impact on Mental Health Score)")
    ax.set_title(f"Top {len(items)} Most Influential Features (Global SHAP)")
    ax.grid(axis="x", linestyle="--", alpha=0.4)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    for bar, val in zip(bars, values):
        ax.text(val + max(values) * 0.01, bar.get_y() + bar.get_height() / 2, f"{val:.3f}", va="center", fontsize=8.5)

    fig.tight_layout()
    return fig


def plot_pca_clusters(
    scatter_df: pd.DataFrame,
    cluster_labels_map: Dict[int, Dict[str, str]],
    explained_variance: List[float],
    user_point: Optional[Tuple[float, float]] = None,
) -> plt.Figure:
    """Plot 2D PCA cluster map and optionally highlight the current user's position."""
    fig, ax = plt.subplots(figsize=(8.5, 5.2))

    for cid in sorted(scatter_df["Cluster"].unique()):
        subset = scatter_df[scatter_df["Cluster"] == cid]
        info = cluster_labels_map[int(cid)]
        ax.scatter(
            subset["PC1"],
            subset["PC2"],
            label=f"C{cid}: {info['name']}",
            color=info["color"],
            alpha=0.55,
            s=30,
            edgecolors="none",
        )

    if user_point is not None:
        ax.scatter(
            [user_point[0]],
            [user_point[1]],
            color="#111827",
            marker="*",
            s=320,
            edgecolors="white",
            linewidths=1.4,
            label="You (Current Input)",
            zorder=10,
        )

    pc1_pct = explained_variance[0] * 100 if len(explained_variance) > 0 else 0
    pc2_pct = explained_variance[1] * 100 if len(explained_variance) > 1 else 0
    ax.set_xlabel(f"Principal Component 1 ({pc1_pct:.1f}% variance)")
    ax.set_ylabel(f"Principal Component 2 ({pc2_pct:.1f}% variance)")
    ax.set_title("Behavioral Segments (PCA 2D Projection)")
    ax.legend(frameon=True, fontsize=8.5, loc="best")
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.tight_layout()
    return fig


def plot_usage_vs_sleep(
    scatter_df: pd.DataFrame,
    cluster_labels_map: Dict[int, Dict[str, str]],
    user_usage: Optional[float] = None,
    user_sleep: Optional[float] = None,
) -> plt.Figure:
    """Plot Avg Daily Social Media Usage vs Sleep Hours colored by cluster."""
    fig, ax = plt.subplots(figsize=(8.5, 5.0))
    for cid in sorted(scatter_df["Cluster"].unique()):
        subset = scatter_df[scatter_df["Cluster"] == cid]
        info = cluster_labels_map[int(cid)]
        ax.scatter(
            subset["Avg_Daily_Usage_Hours"],
            subset["Sleep_Hours_Per_Night"],
            label=f"C{cid}: {info['name']}",
            color=info["color"],
            alpha=0.55,
            s=30,
        )

    if user_usage is not None and user_sleep is not None:
        ax.scatter(
            [user_usage],
            [user_sleep],
            color="#111827",
            marker="*",
            s=320,
            edgecolors="white",
            linewidths=1.4,
            label="You",
            zorder=10,
        )

    ax.set_xlabel("Avg Daily Usage (hours)")
    ax.set_ylabel("Sleep Hours / Night")
    ax.set_title("Social Media Usage vs. Sleep Duration by Segment")
    ax.legend(frameon=True, fontsize=8.5)
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    return fig


def plot_cluster_profiles_grid(
    profiles_df: pd.DataFrame,
    cluster_labels_map: Dict[int, Dict[str, str]],
) -> plt.Figure:
    """Render 2x3 bar chart grid comparing average metrics across clusters."""
    metrics = [
        ("Avg_Daily_Usage_Hours", "Avg Daily Usage (h)"),
        ("Daily_Unlocks", "Daily Unlocks"),
        ("Study_Hours", "Study Hours (h)"),
        ("Physical_Activity_Hours", "Physical Activity (h)"),
        ("Sleep_Hours_Per_Night", "Sleep Hours (h)"),
        ("Mental_Health_Score", "Mental Health Score"),
    ]
    ordered = profiles_df.sort_values("Cluster")
    cluster_ids = ordered["Cluster"].astype(int).tolist()
    colors = [cluster_labels_map[cid]["color"] for cid in cluster_ids]
    x_labels = [f"C{cid}" for cid in cluster_ids]

    fig, axes = plt.subplots(2, 3, figsize=(12.5, 7.2))
    for idx, (col, title) in enumerate(metrics):
        ax = axes[idx // 3, idx % 3]
        vals = ordered[col].values
        bars = ax.bar(x_labels, vals, color=colors, alpha=0.88)
        ax.set_title(title, fontsize=10.5, fontweight="bold")
        ax.grid(axis="y", linestyle="--", alpha=0.35)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, v, f"{v:.1f}", ha="center", va="bottom", fontsize=9)

    fig.tight_layout()
    return fig


def plot_actual_vs_predicted(y_test: List[float], y_pred: List[float], model_name: str) -> plt.Figure:
    """Plot Actual vs Predicted Mental Health Scores on the test set sample."""
    arr_true = np.asarray(y_test, dtype=float)
    arr_pred = np.asarray(y_pred, dtype=float)

    fig, ax = plt.subplots(figsize=(7.5, 5.0))
    ax.scatter(arr_true, arr_pred, alpha=0.5, s=26, color="#2563eb", edgecolors="none")
    low = min(arr_true.min(), arr_pred.min())
    high = max(arr_true.max(), arr_pred.max())
    ax.plot([low, high], [low, high], "--", color="#ef4444", linewidth=1.8, label="Perfect Prediction (y = x)")
    ax.set_xlabel("Actual Mental Health Score")
    ax.set_ylabel("Predicted Mental Health Score")
    ax.set_title(f"Actual vs. Predicted Scores — {model_name}")
    ax.legend(frameon=True, fontsize=9)
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    return fig


def plot_user_vs_cluster_comparison(user_input: Dict[str, object], segment: Dict[str, object]) -> plt.Figure:
    """Side-by-side comparison of user's habits vs. their assigned cluster average."""
    metrics = [
        ("Daily Usage (h)", float(user_input["Avg_Daily_Usage_Hours"]), float(segment["cluster_avg_usage"])),
        ("Study (h)", float(user_input["Study_Hours"]), float(segment["cluster_avg_study"])),
        ("Activity (h)", float(user_input["Physical_Activity_Hours"]), float(segment["cluster_avg_activity"])),
        ("Sleep (h)", float(user_input["Sleep_Hours_Per_Night"]), float(segment["cluster_avg_sleep"])),
    ]
    labels = [m[0] for m in metrics]
    user_vals = [m[1] for m in metrics]
    cluster_vals = [m[2] for m in metrics]

    x = np.arange(len(labels))
    width = 0.36
    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    ax.bar(x - width / 2, user_vals, width, label="Your Input", color="#111827")
    ax.bar(x + width / 2, cluster_vals, width, label="Segment Avg", color=segment["color"], alpha=0.85)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Hours / day")
    ax.set_title("Your Habits vs. Your Behavioral Segment")
    ax.legend(frameon=True, fontsize=9)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    return fig
