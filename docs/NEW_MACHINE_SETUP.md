# Running FinSearch on another laptop

Follow these steps after cloning the repository. You get the same app, numbers and dashboards as on the
original machine. Commands are given for **macOS / Linux** and **Windows (PowerShell)**.

## What a fresh clone does not contain

Three folders are git-ignored because they are large or generated:

| Folder | What it holds | If it is missing |
|---|---|---|
| `data/fiqa/` | The FiQA-2018 dataset (57,638 passages, questions, judgments) | Downloaded automatically on first use (needs internet) |
| `.cache/embeddings/` | Dense vectors for every passage (85 MB) | Recomputed on first Dense/Hybrid use — **about 40 minutes on a laptop CPU** |
| `outputs/` | Benchmark reports, dev tuning sweep, figures | Overview results, Query explorer and Evaluation dashboard stay empty until you re-run the evaluation |

So there are two ways to set up:

- **Path A — copy one file (recommended, about 10 minutes).** Bring `finsearch-artifacts.zip` (about
  103 MB) from the original laptop on a USB stick or Google Drive. Everything works immediately.
- **Path B — rebuild from scratch (about 1 hour on CPU).** No file to copy; reproduces every number yourself.

## 0. On the original laptop first

1. **Push the latest code.** A clone only contains what is on GitHub:
   ```bash
   git add -A && git commit -m "Latest FinSearch" && git push
   ```
   (Large data never goes to GitHub: `data/`, `.cache/`, `outputs/` and the zip below are git-ignored.)
2. **For Path A, make the bundle** and copy it to a USB stick or Google Drive:
   ```bash
   .venv/bin/python scripts/artifacts.py pack       # writes finsearch-artifacts.zip (~103 MB)
   ```

## 1. Prerequisites

- **Python 3.12** (3.11–3.13 also work). Check with `python3 --version` (macOS/Linux) or
  `py -3.12 --version` (Windows). Install from <https://www.python.org/downloads/> if needed; on Windows tick
  *"Add python.exe to PATH"*.
- **Git**, about **3 GB** of free disk (PyTorch is most of it), and internet for the install step.

## 2. Clone the repository

```bash
git clone https://github.com/Rizzwan285/IR_Project.git
cd IR_Project
```

## 3. Create the virtual environment and install

**macOS / Linux**

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
# Linux: CPU-only PyTorch (avoids a ~2 GB CUDA download)
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
# macOS: use instead →  python -m pip install torch
python -m pip install -r requirements.txt
```

**Windows (PowerShell)**

```powershell
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
```

If PowerShell refuses to run `Activate.ps1`, run
`Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once, or skip activation and call
`.venv\Scripts\python.exe` directly in the commands below.

The install takes 3–10 minutes depending on the connection.

## 4. Get the data, embeddings and results

### Path A — copy the bundle (recommended)

Copy `finsearch-artifacts.zip` (made in step 0) into the cloned `IR_Project` folder on the new laptop, then:

```bash
python scripts/artifacts.py unpack finsearch-artifacts.zip
```

It lists every item with `[ok]`. Run `python scripts/artifacts.py check` at any time to see what is present
or missing. Continue with step 5.

### Path B — rebuild everything yourself

Run these from the repository root with the virtual environment active (`python` = the venv's Python):

```bash
python -m src.inspect_dataset                     # downloads FiQA (~18 MB) and writes outputs/dataset_summary.json
python -m src.evaluation.run_baselines --split dev --models tfidf bm25 dense --output-dir outputs/dev
                                                  # first run encodes all passages: ~40 min on CPU, then cached
python -m src.evaluation.tune_fusion              # picks the fusion settings on dev (seconds)
python -m src.evaluation.run_baselines --split test --k-values 1 3 5 10 20 100   # ~8 min
python -m src.evaluation.visualizations           # slide figures in outputs/figures/
```

`tune_fusion` should print `Chosen on dev: {'rrf_k': 5, 'hybrid_alpha': 0.3}`, matching `config.py`. If you
want a quick start and do not need the dashboards yet, the app runs after the first command alone; Dense and
the hybrids will then encode the corpus on their first search.

## 5. Run the app

```bash
./run_app.sh                  # macOS / Linux
```

```powershell
.\run_app.bat                 # Windows
```

Open **http://localhost:8501**. Stop it with `Ctrl+C` in the terminal.

(Equivalent without the launchers: `python -m streamlit run src/ui/app.py`.)

## 6. Check that everything works

1. **Overview** shows the results chart with *Hybrid Weighted* at nDCG@10 = 0.395.
2. **Search** → click the first example question with *Hybrid Weighted* selected. The first search loads BM25
   and the Dense model (about 10–15 s); later searches take under half a second.
3. **Query explorer** shows judged test questions with green "Judged relevant" passages.
4. Optional: `python -m pytest -q` → `97 passed` (fully offline, about 15 s).

## Before a presentation

- Run one Hybrid Weighted search after starting the app, so every model is loaded.
- The app works offline once set up: the launchers switch to offline mode automatically when the MiniLM
  model is in the local Hugging Face cache, which happens after the first Dense search.
- Plug in the charger and disable sleep. Zoom the browser to 90% on small projectors.
- Read [PRESENTATION_GUIDE.md](PRESENTATION_GUIDE.md) for the demo script.

## Troubleshooting

| Symptom | Fix |
|---|---|
| `python3.12: command not found` / `py -3.12` fails | Install Python 3.12, or use 3.11/3.13 (`python3.11 -m venv .venv`). |
| First Dense or Hybrid search runs for many minutes | The embedding cache is missing or was not reused: unpack the bundle (Path A). The cache is reused only when `sentence-transformers` is 5.1.2 (pinned in `requirements.txt`) and the model runs on CPU (the default). |
| Overview has no results chart; dashboard says "No benchmark report found" | `outputs/` is missing — run `python scripts/artifacts.py check`, then unpack the bundle or run the Path B evaluation commands. |
| `pip` fails building `pytrec-eval-terrier` (or `beir`) on Windows | Install the "Desktop development with C++" workload from Visual Studio Build Tools and re-run the install. Or, with Path A, skip both — the app only needs them to download the dataset and re-run evaluations: `Get-Content requirements.txt \| Where-Object { $_ -notmatch '^(beir\|pytrec)' } \| Set-Content req-app.txt`, then `python -m pip install -r req-app.txt`. |
| `Port 8501 is already in use` | Another copy is running: close it, or start on another port with `PORT=8502 ./run_app.sh` (macOS/Linux) or `.venv\Scripts\python.exe -m streamlit run src\ui\app.py --server.port 8502` (Windows). |
| Dataset download fails | Check the internet connection, or use Path A, which includes the dataset. |
| You want GPU encoding (NVIDIA/Apple) | Install the matching PyTorch build and set `FINSEARCH_DEVICE=cuda` (or `mps`). Note the CPU embedding cache will not be reused on that device. |
