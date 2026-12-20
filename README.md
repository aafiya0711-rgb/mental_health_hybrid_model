# 🧠 Student Mental Health — Hybrid ML & Explainable AI

Modular, Docker-ready machine learning project combining:

1. **Supervised Learning** — Predicts a continuous **Mental Health Score (0–10)** using `LinearRegression`, default `RandomForestRegressor`, and tuned `RandomForestRegressor` (`RandomizedSearchCV`), selecting the best model automatically.
2. **Unsupervised Learning** — Segments students into 3 behavioral & stress clusters using **K-Means** (without target leakage), with validation metrics (Silhouette, Calinski-Harabasz, Davies-Bouldin), semantic segment names, and 2D PCA projection.
3. **Explainable AI (SHAP)** — Explains *every* individual prediction with a local SHAP waterfall plot + factor impact table, plus global SHAP beeswarm and feature importance charts.
4. **Interactive Web UI** — Production-configured **Streamlit** app ready to run anywhere via Docker or free public hosting.

---

## Project Structure

```text
mental_health_hybrid_ml/
├── .streamlit/config.toml         # Headless server & UI theme
├── data/student.csv               # Dataset (self-contained for Docker)
├── artifacts/                     # Trained models, bundles, metrics & profiles
├── src/
│   ├── config.py                  # Central paths, features & hyperparameters
│   ├── data/ingestion.py          # Loading, validation, unified cleaning
│   ├── features/preprocessing.py  # ColumnTransformer builders (sup & unsup)
│   ├── models/
│   │   ├── supervised.py          # Training, tuning, evaluation & selection
│   │   └── unsupervised.py        # K-Means, PCA, metrics & segment naming
│   ├── explainability/
│   │   └── shap_explainer.py      # TreeSHAP / LinearSHAP local & global service
│   ├── pipeline/
│   │   ├── train.py               # End-to-end training CLI
│   │   └── predict.py             # Unified HybridMentalHealthPredictor
│   └── utils/logger.py            # Structured logging
├── app/
│   ├── streamlit_app.py           # 3-tab Streamlit dashboard
│   └── charts.py                  # Headless-safe Matplotlib/SHAP visualizations
├── tests/test_pipeline.py         # Smoke tests
├── Dockerfile                     # Simple container image for the Streamlit app
├── docker-compose.yml             # One-command run with port 8501 mapped
└── requirements.txt
```

---

## 1. Run Locally (Python)

```bash
cd mental_health_hybrid_ml
python -m venv .venv
# Windows: .venv\Scripts\activate  |  Linux/Mac: source .venv/bin/activate
pip install -r requirements.txt

# Train supervised, unsupervised & SHAP artifacts
python -m src.pipeline.train

# Launch Streamlit dashboard
streamlit run app/streamlit_app.py
```

Run smoke tests:

```bash
pytest -v
```

---

## 2. Build & Run with Docker

```bash
cd mental_health_hybrid_ml

# Build image (pre-trains artifacts during build)
docker build -t mental-health-hybrid-ml:latest .

# Run container
docker run -p 8501:8501 mental-health-hybrid-ml:latest
```

Or with Docker Compose (no manual `-p` flag needed):

```bash
docker compose up -d
# Rebuild after code changes:
docker compose up -d --build
```

Open `http://localhost:8501`.

---

## 3. Make It Available to Everyone on the Internet

Choose any option below — all work directly with this folder:

### Option A: Hugging Face Spaces (Free, Docker)
1. Create a new Space on [huggingface.co/spaces](https://huggingface.co/spaces) and choose **Docker** SDK.
2. Push this `mental_health_hybrid_ml/` folder to the Space repo.
3. Add a variable `PORT=7860` in the Space settings (or update `app_port: 7860` in the Space README frontmatter).
4. Your app gets a permanent public HTTPS URL.

### Option B: Render (Free, Docker)
1. Push this folder to a GitHub repository.
2. Go to [render.com](https://render.com) → **New → Web Service**, select your repo, and choose **Docker**.
3. Render automatically builds `Dockerfile` and exposes your app on a public `https://*.onrender.com` URL.

### Option C: Streamlit Community Cloud (Free, No Docker needed)
1. Push this folder to GitHub.
2. Go to [share.streamlit.io](https://share.streamlit.io) → **New app**.
3. Set main file path to `app/streamlit_app.py`.
4. The app automatically trains artifacts on first boot if absent and serves a public URL.

### Option D: Instant Temporary Link from Your Docker Container
While `docker run -p 8501:8501 mental-health-hybrid-ml:latest` is running locally, share it globally using a tunnel such as Cloudflare Tunnel:

```bash
cloudflared tunnel --url http://localhost:8501
```

---

## Improvements Over the Original Monolithic Code
- Fixed filename case mismatch (`Top_countries.pkl` vs `top_countries.pkl`) that breaks on Linux/Docker.
- Unified cleaning logic across supervised and unsupervised pipelines (deduplication, negative `Physical_Activity_Hours` clipping).
- Fixed evaluation typo where Tuned RF printed its test R² as its training R².
- Added deterministic, risk-ordered semantic names to K-Means clusters instead of arbitrary cluster numbers.
- Added exact **SHAP** local waterfall plots, readable feature tables, and precomputed global summary plots.
- Added PCA 2D projection plotting the user's current input right inside the student cohort.
