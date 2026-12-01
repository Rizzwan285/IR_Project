# FinSearch — self-contained, CPU-only image of the Streamlit app.
# Build:  docker build -t finsearch .
# Run:    docker run -p 8501:8501 finsearch      → http://localhost:8501
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 \
    HF_HOME=/app/.hf MPLCONFIGDIR=/tmp/matplotlib
WORKDIR /app

# CPU PyTorch first (avoids ~2 GB of CUDA wheels), then the pinned application libraries.
COPY requirements.txt .
RUN pip install torch --index-url https://download.pytorch.org/whl/cpu && pip install -r requirements.txt

COPY config.py ./
COPY src ./src
COPY .streamlit ./.streamlit

# Dataset (official BEIR archive) and the pinned MiniLM checkpoint are fetched at build time,
# so the running container never needs the network.
RUN python -c "from src.data_loader import ensure_dataset; ensure_dataset()" && rm -f data/fiqa.zip
RUN python -c "from config import DEFAULTS as D; from sentence_transformers import SentenceTransformer as S; S(D.dense_model, revision=D.dense_revision)"

# Precomputed artifacts: the passage-embedding cache (avoids a ~40-minute CPU encoding at startup)
# and the saved benchmark/tuning reports read by the dashboard and the Query explorer.
COPY .cache/embeddings ./.cache/embeddings
COPY outputs/baseline_eval.json outputs/fusion_tuning_dev.json outputs/dataset_summary.json ./outputs/
COPY outputs/figures ./outputs/figures
COPY outputs/presentation ./outputs/presentation

# Hugging Face Spaces runs containers as uid 1000; keep the app tree readable and writable for it.
RUN chmod -R a+rwX /app
ENV HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PORT=8501 FINSEARCH_PUBLIC=1
EXPOSE 8501
HEALTHCHECK CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8501/_stcore/health')"
CMD ["sh", "-c", "streamlit run src/ui/app.py --server.port ${PORT} --server.address 0.0.0.0"]
