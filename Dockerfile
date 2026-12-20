FROM python:3.11-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    MPLBACKEND=Agg \
    PORT=8501

# OpenMP runtime required by scikit-learn / numba / shap
RUN apt-get update && \
    apt-get install -y --no-install-recommends libgomp1 && \
    rm -rf /var/lib/apt/lists/*

# Install dependencies first for Docker layer caching
COPY requirements.txt .
RUN pip install -r requirements.txt

# Copy project files
COPY .streamlit/ ./.streamlit/
COPY data/ ./data/
COPY src/ ./src/
COPY app/ ./app/

# Train model artifacts during build for fast startup
RUN python -m src.pipeline.train

EXPOSE 8501

CMD ["sh", "-c", "exec streamlit run app/streamlit_app.py --server.address=0.0.0.0 --server.port=${PORT:-8501} --server.headless=true"]
