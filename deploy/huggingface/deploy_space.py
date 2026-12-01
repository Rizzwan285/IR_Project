"""Assemble (and optionally upload) a Hugging Face Space for FinSearch.

    python deploy/huggingface/deploy_space.py                    # stage into build/space/ only
    python deploy/huggingface/deploy_space.py --push USER/finsearch   # stage, create the Space, upload

The staged folder holds the committed code plus the git-ignored artifacts the app needs at
runtime: the FiQA files, the dense embedding cache (so the Space never re-encodes the corpus)
and the saved reports. Uploading uses the token from `hf auth login`; the Space is created
public unless --private is given.
"""
import argparse
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
RUNTIME = [  # git-ignored files the running app reads
    "data/fiqa/corpus.jsonl", "data/fiqa/queries.jsonl", "data/fiqa/qrels",
    ".cache/embeddings",
    "outputs/baseline_eval.json", "outputs/fusion_tuning_dev.json", "outputs/dataset_summary.json",
    "outputs/figures", "outputs/presentation/baseline_eval.json", "outputs/presentation/analysis_test.json",
    "outputs/presentation/illustrations.json", "outputs/presentation/bm25_grid_dev.json",
    "outputs/presentation/fusion_tuning_dev.json", "outputs/presentation/latency_test.json",
    "outputs/presentation/preprocessing_ablation_dev_k1_1.5_b_0.75.json",
    "outputs/presentation/preprocessing_ablation_dev_k1_1.0_b_0.5.json", "outputs/presentation/figures",
]
SKIP = ("tests/", "deploy/", ".claude/")


def stage(target):
    if target.exists():
        shutil.rmtree(target)
    target.mkdir(parents=True)
    tracked = subprocess.run(["git", "ls-files"], cwd=ROOT, check=True, capture_output=True, text=True).stdout.split()
    for name in tracked:
        if name.startswith(SKIP) or name == "README.md":
            continue
        (target / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / name, target / name)
    for name in RUNTIME:
        source = ROOT / name
        if not source.exists():
            raise SystemExit(f"Missing {name}: run the dataset download and evaluation first (see README).")
        if source.is_dir():
            shutil.copytree(source, target / name, dirs_exist_ok=True)
        else:
            (target / name).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target / name)
    (target / ".gitignore").unlink(missing_ok=True)  # it ignores data/ and outputs/, which the Space needs
    shutil.copy2(HERE / "Dockerfile", target / "Dockerfile")
    shutil.copy2(HERE / "SPACE_README.md", target / "README.md")
    (target / ".dockerignore").write_text(".git\n__pycache__/\n*.pyc\n")
    size = sum(f.stat().st_size for f in target.rglob("*") if f.is_file()) / 2**20
    print(f"Staged {sum(1 for f in target.rglob('*') if f.is_file())} files ({size:.0f} MiB) in {target}")


def push(target, repo_id, private):
    from huggingface_hub import HfApi
    api = HfApi()
    api.create_repo(repo_id, repo_type="space", space_sdk="docker", private=private, exist_ok=True)
    api.upload_folder(folder_path=str(target), repo_id=repo_id, repo_type="space",
                      commit_message="Deploy FinSearch")
    print(f"Uploaded. Build logs and app: https://huggingface.co/spaces/{repo_id}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--target", default=str(ROOT / "build" / "space"))
    parser.add_argument("--push", metavar="USER/SPACE", help="create/update this Space and upload the staged folder")
    parser.add_argument("--private", action="store_true", help="create the Space as private")
    args = parser.parse_args()
    target = Path(args.target)
    stage(target)
    if args.push:
        push(target, args.push, args.private)


if __name__ == "__main__":
    main()
