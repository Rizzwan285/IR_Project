# FinSearch on Hugging Face Spaces (Docker SDK). Built from the folder assembled by
# deploy/huggingface/deploy_space.py, which adds the dataset, embedding cache and reports.
FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1

# Spaces run the container as uid 1000.
RUN useradd -m -u 1000 user
ENV HOME=/home/user PATH=/home/user/.local/bin:$PATH HF_HOME=/home/user/.cache/huggingface
WORKDIR /home/user/app

# Exact verified environment (CPU-only PyTorch). Same sentence-transformers version as the
# local run, so the shipped embedding cache is reused instead of re-encoding for 40+ minutes.
COPY --chown=user requirements.lock .
RUN pip install --extra-index-url https://download.pytorch.org/whl/cpu -r requirements.lock

USER user
# Bake the pinned MiniLM checkpoint into the image so the app starts offline.
RUN python -c "from sentence_transformers import SentenceTransformer; \
SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2', revision='c9745ed1d9f207416be6d2e6f8de32d1f16199bf', device='cpu')"

COPY --chown=user . .

ENV HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 FINSEARCH_PUBLIC=1 OMP_NUM_THREADS=2
EXPOSE 7860
CMD ["python", "-m", "streamlit", "run", "src/ui/app.py", "--server.port=7860", "--server.address=0.0.0.0", "--server.headless=true"]
