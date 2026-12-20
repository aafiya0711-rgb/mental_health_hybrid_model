"""Streamlit interface for the Hybrid Mental Health ML System.

Combines:
1. Supervised regression (continuous Mental Health Score prediction, 0–10)
2. Unsupervised K-Means behavioral segmentation (3 risk-ordered profiles)
3. SHAP explainability (local waterfall + global summary & feature importance)
"""

import sys
from pathlib import Path

# Ensure project root is importable regardless of where `streamlit run` is invoked
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd
import streamlit as st

from app.charts import (
    plot_actual_vs_predicted,
    plot_cluster_profiles_grid,
    plot_global_importance_bar,
    plot_pca_clusters,
    plot_shap_beeswarm,
    plot_shap_waterfall,
    plot_usage_vs_sleep,
    plot_user_vs_cluster_comparison,
)
from src.pipeline.predict import HybridMentalHealthPredictor, artifacts_exist
from src.pipeline.train import run_training_pipeline

st.set_page_config(
    page_title="Mental Health Hybrid ML & SHAP",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_resource(show_spinner=False)
def load_predictor() -> HybridMentalHealthPredictor:
    """Load trained artifacts once per process, auto-training on first run if absent."""
    if not artifacts_exist():
        run_training_pipeline()
    return HybridMentalHealthPredictor()


def render_sidebar(metadata: dict) -> None:
    """Show concise system overview and model metadata in the sidebar."""
    with st.sidebar:
        st.header("🧠 Hybrid ML System")
        st.markdown(
            "Combines **supervised regression**, **unsupervised clustering**, "
            "and **SHAP explainability** in one modular, Docker-ready app."
        )
        st.divider()
        st.metric("Best Regressor", metadata["best_model_name"])
        best_metrics = next(
            m for m in metadata["supervised_metrics"] if m["model"] == metadata["best_model_name"]
        )
        col1, col2 = st.columns(2)
        col1.metric("Test R²", f"{best_metrics['test_r2']:.3f}")
        col2.metric("MAE", f"{best_metrics['mae']:.3f}")
        st.metric("Silhouette Score", f"{metadata['unsupervised_metrics']['silhouette_score']:.3f}")
        st.metric("SHAP Explainer", metadata["explainer_type"].upper())
        st.divider()
        st.caption(
            f"Trained on {metadata['dataset_rows']:,} cleaned student records.\n\n"
            "Disclaimer: Predictions are educational/illustrative and **not** a clinical assessment."
        )


def render_prediction_tab(predictor: HybridMentalHealthPredictor) -> None:
    """Interactive form + unified score, segment, and SHAP explanation."""
    metadata = predictor.metadata
    opts = metadata["category_options"]

    with st.form("hybrid_prediction_form"):
        st.subheader("Student Profile & Lifestyle Habits")

        c1, c2, c3, c4 = st.columns(4)
        with c1:
            age = st.number_input("Age", min_value=15, max_value=30, value=21, step=1)
        with c2:
            gender = st.selectbox("Gender", opts["Gender"])
        with c3:
            academic_level = st.selectbox("Academic Level", opts["Academic_Level"])
        with c4:
            country = st.selectbox("Country", opts["Country"])

        c5, c6, c7, c8 = st.columns(4)
        with c5:
            avg_daily_usage = st.number_input(
                "Avg Daily Usage (hrs)", min_value=0.0, max_value=15.0, value=5.0, step=0.1
            )
        with c6:
            daily_unlocks = st.number_input(
                "Daily Phone Unlocks", min_value=0, max_value=350, value=160, step=1
            )
        with c7:
            platform = st.selectbox("Most Used Platform", opts["Most_Used_Platform"])
        with c8:
            purpose = st.selectbox("Purpose of Use", opts["Purpose_Of_Use"])

        c9, c10, c11, c12 = st.columns(4)
        with c9:
            study_hours = st.number_input(
                "Study Hours / day", min_value=0.0, max_value=15.0, value=3.0, step=0.1
            )
        with c10:
            physical_activity = st.number_input(
                "Physical Activity (hrs/day)", min_value=0.0, max_value=10.0, value=1.5, step=0.1
            )
        with c11:
            sleep_hours = st.number_input(
                "Sleep Hours / night", min_value=0.0, max_value=14.0, value=6.8, step=0.1
            )
        with c12:
            stress_level = st.select_slider(
                "Stress Level", options=opts["Stress_Level"], value="Medium"
            )

        submitted = st.form_submit_button(
            "Analyze Profile (Score + Segment + SHAP)", type="primary", use_container_width=True
        )

    if not submitted:
        st.info("Adjust the profile above and click **Analyze Profile** to generate predictions and explanations.")
        return

    user_input = {
        "Age": age,
        "Gender": gender,
        "Country": country,
        "Academic_Level": academic_level,
        "Most_Used_Platform": platform,
        "Purpose_Of_Use": purpose,
        "Avg_Daily_Usage_Hours": avg_daily_usage,
        "Daily_Unlocks": daily_unlocks,
        "Study_Hours": study_hours,
        "Physical_Activity_Hours": physical_activity,
        "Sleep_Hours_Per_Night": sleep_hours,
        "Stress_Level": stress_level,
    }

    with st.spinner("Running hybrid prediction, clustering, and SHAP explanation..."):
        result = predictor.predict(user_input, top_k_shap=10)

    score = result["predicted_score"]
    status = result["score_status"]
    segment = result["segment"]
    shap_res = result["shap"]

    st.divider()
    st.subheader("1. Hybrid Prediction Result")

    col_score, col_seg = st.columns([1, 1.35])
    with col_score:
        st.metric("Predicted Mental Health Score", f"{score:.2f} / 10", delta=status["label"])
        st.progress(score / 10.0)
        getattr(st, status["level"])(status["message"])

    with col_seg:
        st.markdown(
            f"""
            <div style="padding:16px; border-radius:10px; border-left:6px solid {segment['color']}; background-color:#f8fafc;">
                <div style="font-size:0.85rem; color:#475569;">BEHAVIORAL SEGMENT (CLUSTER {segment['cluster_id']})</div>
                <div style="font-size:1.35rem; font-weight:700; color:#0f172a; margin:4px 0;">{segment['segment_name']}</div>
                <div style="font-size:0.9rem; color:#334155; margin-bottom:8px;">{segment['description']}</div>
                <div style="font-size:0.88rem; color:#0f172a;"><b>Suggested focus:</b> {segment['recommendation']}</div>
                <div style="font-size:0.8rem; color:#64748b; margin-top:8px;">Cluster avg score: <b>{segment['cluster_avg_score']:.2f}/10</b> · Risk tier: <b>{segment['risk_level']}</b></div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.divider()
    st.subheader("2. SHAP Explainability — Why did the model predict this score?")
    st.caption(
        f"Baseline (average training prediction): **{shap_res['base_value']:.2f}**. "
        "Red bars push the predicted score **higher**; blue bars push it **lower**."
    )

    shap_col_left, shap_col_right = st.columns([1.35, 1])
    with shap_col_left:
        wf_fig = plot_shap_waterfall(shap_res["explanation"], max_display=10)
        st.pyplot(wf_fig, use_container_width=True)
    with shap_col_right:
        contrib_df = pd.DataFrame(shap_res["top_contributions"])[
            ["feature", "value", "shap_value", "direction"]
        ].rename(
            columns={
                "feature": "Feature",
                "value": "Input",
                "shap_value": "SHAP Impact",
                "direction": "Effect",
            }
        )
        contrib_df["SHAP Impact"] = contrib_df["SHAP Impact"].map(lambda v: f"{v:+.3f}")
        st.dataframe(contrib_df, use_container_width=True, hide_index=True)

    st.divider()
    st.subheader("3. Where You Sit in the Student Cohort")
    pos_col1, pos_col2 = st.columns(2)
    with pos_col1:
        unsup = predictor.unsupervised_bundle
        pca_fig = plot_pca_clusters(
            unsup["scatter_sample"],
            unsup["cluster_labels_map"],
            unsup["pca_explained_variance"],
            user_point=(segment["pca_x"], segment["pca_y"]),
        )
        st.pyplot(pca_fig, use_container_width=True)
    with pos_col2:
        cmp_fig = plot_user_vs_cluster_comparison(user_input, segment)
        st.pyplot(cmp_fig, use_container_width=True)

    with st.expander("View processed model input"):
        st.dataframe(result["processed_input"].T.rename(columns={0: "Value"}), use_container_width=True)


def render_clusters_tab(predictor: HybridMentalHealthPredictor) -> None:
    """Unsupervised segmentation dashboard."""
    unsup = predictor.unsupervised_bundle
    metrics = unsup["metrics"]
    cluster_map = unsup["cluster_labels_map"]

    st.subheader("K-Means Behavioral Segmentation Overview")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Clusters (K)", metrics["n_clusters"])
    m2.metric("Silhouette Score", f"{metrics['silhouette_score']:.3f}", help="Higher is better (-1 to 1)")
    m3.metric("Calinski-Harabasz", f"{metrics['calinski_harabasz_score']:.1f}", help="Higher is better")
    m4.metric("Davies-Bouldin", f"{metrics['davies_bouldin_score']:.3f}", help="Lower is better")

    st.markdown("#### Cluster Profiles (Mean Values)")
    profiles_df = unsup["cluster_profiles"].copy()
    display_cols = [
        "Cluster",
        "Segment_Name",
        "Count",
        "Avg_Daily_Usage_Hours",
        "Daily_Unlocks",
        "Study_Hours",
        "Physical_Activity_Hours",
        "Sleep_Hours_Per_Night",
        "Stress_Level_Ordinal",
        "Mental_Health_Score",
    ]
    st.dataframe(profiles_df[display_cols], use_container_width=True, hide_index=True)

    st.pyplot(plot_cluster_profiles_grid(profiles_df, cluster_map), use_container_width=True)

    c1, c2 = st.columns(2)
    with c1:
        st.pyplot(
            plot_pca_clusters(
                unsup["scatter_sample"],
                cluster_map,
                unsup["pca_explained_variance"],
            ),
            use_container_width=True,
        )
    with c2:
        st.pyplot(
            plot_usage_vs_sleep(unsup["scatter_sample"], cluster_map),
            use_container_width=True,
        )

    st.markdown("#### Categorical Distributions by Cluster")
    cat_dists = unsup["categorical_distributions"]
    selected_cat = st.selectbox("Select attribute to inspect", list(cat_dists.keys()))
    dist_df = pd.DataFrame.from_dict(cat_dists[selected_cat], orient="index")
    dist_df.index = [f"Cluster {idx} — {cluster_map[int(idx)]['name']}" for idx in dist_df.index]
    st.dataframe((dist_df * 100).round(1).astype(str) + "%", use_container_width=True)


def render_model_tab(predictor: HybridMentalHealthPredictor) -> None:
    """Supervised model evaluation & global SHAP insights."""
    metadata = predictor.metadata
    exp = predictor.explainer_bundle

    st.subheader("Supervised Model Comparison")
    metrics_df = pd.DataFrame(metadata["supervised_metrics"]).rename(
        columns={
            "model": "Model",
            "train_r2": "Train R²",
            "test_r2": "Test R²",
            "mae": "MAE",
            "rmse": "RMSE",
        }
    )
    st.dataframe(metrics_df, use_container_width=True, hide_index=True)
    st.success(f"Active production model: **{metadata['best_model_name']}**")
    if metadata.get("best_params"):
        st.caption(f"Best tuned hyperparameters: `{metadata['best_params']}`")

    c1, c2 = st.columns(2)
    with c1:
        residuals = metadata["residuals_sample"]
        st.pyplot(
            plot_actual_vs_predicted(
                residuals["y_test"], residuals["y_pred"], metadata["best_model_name"]
            ),
            use_container_width=True,
        )
    with c2:
        st.pyplot(
            plot_global_importance_bar(exp["global_importance"], top_n=12),
            use_container_width=True,
        )

    st.divider()
    st.subheader("Global SHAP Summary (Beeswarm)")
    st.caption(
        "Each dot represents one student from the training sample. "
        "Color encodes the feature value (red = high, blue = low); horizontal position shows the impact on the predicted score."
    )
    st.pyplot(
        plot_shap_beeswarm(
            exp["global_shap_values"],
            exp["global_features_matrix"],
            exp["feature_names"],
            max_display=12,
        ),
        use_container_width=True,
    )


def main() -> None:
    if not artifacts_exist():
        with st.spinner("First-time setup: training supervised, unsupervised, and SHAP artifacts..."):
            predictor = load_predictor()
    else:
        predictor = load_predictor()

    render_sidebar(predictor.metadata)

    st.title("🧠 Student Mental Health — Hybrid ML & Explainable AI")
    st.write(
        "Predict a continuous **Mental Health Score (0–10)**, discover the student's **behavioral segment**, "
        "and inspect **SHAP explanations** driving every prediction."
    )

    tab_predict, tab_clusters, tab_models = st.tabs(
        ["🔮 Predict & Explain", "🧩 Behavioral Segments", "📊 Model Performance & Global SHAP"]
    )
    with tab_predict:
        render_prediction_tab(predictor)
    with tab_clusters:
        render_clusters_tab(predictor)
    with tab_models:
        render_model_tab(predictor)


if __name__ == "__main__":
    main()
