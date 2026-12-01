#!/usr/bin/env bash
# Launch the FinSearch Streamlit app from the repository root, using the project's virtualenv.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
if [ ! -x .venv/bin/python ]; then
  echo "Virtual environment not found at .venv. See README.md, section Setup." >&2
  exit 1
fi
# The pinned MiniLM checkpoint is cached after first use; run offline so a flaky network cannot stall startup.
if [ -d "${HF_HOME:-$HOME/.cache/huggingface}/hub/models--sentence-transformers--all-MiniLM-L6-v2" ]; then
  export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}" TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"
fi
echo "FinSearch → http://localhost:${PORT:-8501}"
exec .venv/bin/python -m streamlit run src/ui/app.py --server.port "${PORT:-8501}" "$@"
