"""Move the git-ignored runtime files between machines as one zip.

    python scripts/artifacts.py pack            # on a machine that has run everything
    python scripts/artifacts.py unpack finsearch-artifacts.zip   # on a fresh clone
    python scripts/artifacts.py check           # what is present / missing here

A clone contains only code. The app also needs the FiQA files, the dense embedding cache
(otherwise the first Dense search re-encodes 57,638 passages: ~40 minutes on a CPU) and the saved
benchmark reports and experiment files read by the app and the Presentation page. Standard library
only, so it works before any dependency is installed, on Linux, macOS and Windows.
"""
import argparse
from pathlib import Path
import sys
import zipfile

ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = {
    "data/fiqa": "FiQA corpus, queries and judgments (downloads automatically if missing)",
    ".cache/embeddings": "Dense passage embeddings (else ~40 min CPU encoding on first Dense search)",
    "outputs/baseline_eval.json": "Original test-split benchmark (kept for the original vs final comparison)",
    "outputs/fusion_tuning_dev.json": "Original dev-split fusion sweep",
    "outputs/presentation": "Final dev experiments, final test benchmark, latency, analysis (app + presentation)",
    "outputs/dataset_summary.json": "Dataset statistics",
    "outputs/dev/baseline_eval.json": "Dev-split baseline rankings (only needed to re-run tuning)",
    "outputs/figures": "Slide-ready PNG/SVG figures",
}


def files():
    for name in ARTIFACTS:
        path = ROOT / name
        if path.is_dir():
            yield from (p for p in sorted(path.rglob("*")) if p.is_file())
        elif path.is_file():
            yield path


def check():
    missing = 0
    for name, purpose in ARTIFACTS.items():
        present = (ROOT / name).exists()
        missing += not present
        print(f"  [{'ok' if present else '--'}] {name:34} {purpose}")
    return missing


def pack(output):
    if check():
        sys.exit("Some artifacts are missing here; pack on the machine that ran the evaluation.")
    with zipfile.ZipFile(output, "w", zipfile.ZIP_DEFLATED) as archive:
        for path in files():
            archive.write(path, path.relative_to(ROOT).as_posix())
    print(f"Wrote {output} ({Path(output).stat().st_size / 2**20:.0f} MiB). Copy it to the other laptop.")


def unpack(source):
    with zipfile.ZipFile(source) as archive:
        names = archive.namelist()
        if any(n.startswith("/") or ".." in Path(n).parts for n in names):
            sys.exit("Refusing an archive with absolute or parent-directory paths.")
        if not all(any(n.startswith(prefix) for prefix in ARTIFACTS) for n in names):
            sys.exit("This does not look like a FinSearch artifacts archive.")
        archive.extractall(ROOT)
    print(f"Extracted {len(names)} files into {ROOT}")
    check()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("check")
    packer = sub.add_parser("pack")
    packer.add_argument("output", nargs="?", default=str(ROOT / "finsearch-artifacts.zip"))
    unpacker = sub.add_parser("unpack")
    unpacker.add_argument("archive")
    args = parser.parse_args()
    if args.command == "check":
        check()
    elif args.command == "pack":
        pack(args.output)
    else:
        unpack(args.archive)


if __name__ == "__main__":
    main()
