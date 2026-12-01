# Deploying FinSearch

The app needs about **1.4 GB of RAM** once every model is loaded (measured in the container), 1 CPU core is
enough, and it must ship three generated artifacts that Git ignores:

| Artifact | Size | Why it must ship |
|---|---|---|
| `.cache/embeddings/*.npz` | 85 MB | Without it the server re-encodes 57,638 passages at startup (~40 min on CPU) |
| `outputs/baseline_eval.json` (+ `fusion_tuning_dev.json`, `dataset_summary.json`, `figures/`) | 30 MB | The original run, used for the original versus final comparison |
| `outputs/presentation/` (without `dev/` and `logs/`) | 32 MB | Final results read by the dashboard, Query explorer and Presentation page |
| FiQA dataset | 47 MB | Downloaded automatically by the Docker build, so it does not need to ship |

Pick the option that matches who needs to open the app.

## Option 1: Present from your laptop (simplest, works offline)

```bash
./run_app.sh                                   # http://localhost:8501
./run_app.sh --server.address 0.0.0.0         # also reachable by others on the same Wi-Fi
hostname -I                                    # your LAN address → http://<that-address>:8501
```

If others cannot connect, allow the port: `sudo ufw allow 8501/tcp`.

## Option 2: Docker on any machine (verified)

The repository root contains a `Dockerfile` and `.dockerignore`. The image installs CPU-only PyTorch,
downloads the dataset and the pinned MiniLM checkpoint at build time, copies the embedding cache and
reports, and runs fully offline with `FINSEARCH_PUBLIC=1` (visitors cannot change the data/report folders).

```bash
docker build -t finsearch .                    # ~3.5 GB image; needs internet during the build only
docker run -d --name finsearch -p 8501:8501 --restart unless-stopped finsearch
# open http://localhost:8501   (or http://<server-ip>:8501)
docker logs -f finsearch                       # watch startup
docker stop finsearch && docker rm finsearch   # remove
```

Run the build from a checkout that has the three artifacts above (this machine does). To move the image to
another computer without rebuilding: `docker save finsearch | gzip > finsearch.tar.gz`, copy the file, then
`gunzip -c finsearch.tar.gz | docker load`.

## Option 3: Public URL on Hugging Face Spaces (free)

The free CPU tier (2 vCPU, 16 GB RAM) comfortably fits the app. These steps need your own Hugging Face account
and were not executed here.

1. Create a Space at <https://huggingface.co/new-space>: SDK **Docker**, template **Blank**, hardware
   **CPU basic**, visibility of your choice.
2. Install Git LFS (`sudo apt install git-lfs && git lfs install`); Spaces reject large or binary files
   pushed without it.
3. Clone the Space and copy the app into it:

   ```bash
   git clone https://huggingface.co/spaces/<your-username>/<space-name> finsearch-space
   cd finsearch-space
   SRC=~/Documents/Projects/IR_Project
   cp -r $SRC/{Dockerfile,.dockerignore,requirements.txt,config.py,src,.streamlit} .
   mkdir -p .cache outputs && cp -r $SRC/.cache/embeddings .cache/
   cp -r $SRC/outputs/{baseline_eval.json,fusion_tuning_dev.json,dataset_summary.json,figures,presentation} outputs/
   rm -rf outputs/presentation/{dev,logs}
   find . -name __pycache__ -prune -exec rm -rf {} +
   ```

4. Replace the Space's `README.md` with this header (it tells Spaces which port the app uses):

   ```yaml
   ---
   title: FinSearch
   emoji: 💹
   colorFrom: blue
   colorTo: green
   sdk: docker
   app_port: 8501
   ---
   ```

5. Track the large files with LFS, then push:

   ```bash
   git lfs track "*.npz" "*.png" "outputs/baseline_eval.json" "outputs/presentation/baseline_eval.json"
   git add .gitattributes . && git commit -m "Deploy FinSearch" && git push
   ```

6. The Space builds the image (about 5 to 10 minutes) and then serves it at
   `https://huggingface.co/spaces/<your-username>/<space-name>`. The first search with Dense or a hybrid
   takes a few seconds while the models load; later searches are fast. A free Space sleeps after a period of
   inactivity and takes a minute or two to wake, so open it shortly before you present.

## Option 4: Any cloud VM or container host

Render, Railway, Fly.io, Google Cloud Run or a plain VM (AWS EC2, GCP, Azure) can run the same image. Choose an
instance with **at least 2 GB of RAM**, expose port 8501 (or set the `PORT` environment variable the host
expects; the image honours it), and push the image built in Option 2 to the host's registry. Hosts that
build from a Git repository need the three artifacts above, which are not in this repository.

**Streamlit Community Cloud** is not a good fit: it builds straight from the GitHub repository, which does not
contain the embedding cache or reports, and its memory allowance is tight for 1.4 GB.

## Updating a deployment

After re-running the evaluation (`docs/RESULTS.md`), rebuild the image (Option 2) or copy the new
`outputs/` files into the Space and push (Option 3). If the corpus or the dense checkpoint changes, the
embedding-cache file name changes too; ship the new `.npz` and delete the old one.
