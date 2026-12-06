"""Build a self-contained release archive (cross-platform: pure Python, no zip CLI needed).

    python scripts/package.py

creates dist/pubmed-llm-extraction.zip with everything under a `pubmed-llm-extraction/` folder:
    source code, tests, Docker files, README (with its chart images), PROBLEM.md, LICENSE.md
    and LLM cache
    output/papers.csv, output/entities.csv   extracted data
    output/run_metadata.json                 how the outputs were produced
    output/visual_analysis.xlsx              visual analysis

It refuses to package outputs of a partial run (--max-papers, failed or skipped papers) and any
file that contains the configured LLM API key.
"""

import json
import os
import sys
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

ARCHIVE_NAME = "pubmed-llm-extraction"
ROOT = Path(__file__).resolve().parents[1]
DIST = ROOT / "dist"

CODE_ITEMS = [
    "README.md",
    "PROBLEM.md",
    "LICENSE.md",
    "pyproject.toml",
    "requirements.lock",
    "Dockerfile",
    "docker-compose.yml",
    ".dockerignore",
    ".env.example",
    ".gitignore",
    "src",
    "tests",
    "scripts",
    "docs",  # chart images shown in the README
    "data/cache",  # cached LLM answers: anyone can reproduce the CSVs without an API key
    "output/.gitkeep",
]
OUTPUTS = [
    "output/papers.csv",
    "output/entities.csv",
    "output/run_metadata.json",
    "output/visual_analysis.xlsx",
]
EXCLUDED_DIRS = {"__pycache__", ".pytest_cache", ".ruff_cache", ".venv"}
EXCLUDED_SUFFIXES = {".pyc", ".tmp"}


class PackagingError(Exception):
    """The archives cannot be built safely."""


def code_files(root: Path = ROOT) -> list[Path]:
    files: list[Path] = []
    for item in CODE_ITEMS:
        path = root / item
        candidates = [path] if path.is_file() else sorted(path.rglob("*"))
        files += [
            p
            for p in candidates
            if p.is_file()
            and p.name != ".env"
            and p.suffix not in EXCLUDED_SUFFIXES
            and not EXCLUDED_DIRS.intersection(p.relative_to(root).parts)
        ]
    return files


def configured_api_key(root: Path = ROOT) -> str | None:
    key = os.environ.get("LLM_API_KEY", "").strip()
    env_file = root / ".env"
    if not key and env_file.exists():
        for line in env_file.read_text("utf-8").splitlines():
            if line.startswith("LLM_API_KEY="):
                key = line.split("=", 1)[1].strip().strip("\"'")
    return key or None


def assert_no_secrets(files: list[Path], key: str | None) -> None:
    if not key:
        return
    for path in files:
        if key.encode() in path.read_bytes():
            raise PackagingError(f"{path.name} contains the LLM API key - refusing to package it.")


def assert_complete_run(metadata_path: Path) -> None:
    """Only a full, successful run may be packaged - not a --max-papers trial."""
    metadata = json.loads(metadata_path.read_text("utf-8"))
    counts = metadata.get("status_counts", {})
    problems = []
    if metadata.get("max_papers"):
        problems.append(f"it was limited to --max-papers {metadata['max_papers']}")
    if metadata.get("papers") != metadata.get("total_found"):
        problems.append(
            f"it covers {metadata.get('papers')} of {metadata.get('total_found')} papers"
        )
    if counts.get("failed") or counts.get("skipped"):
        problems.append(f"some papers failed or were skipped ({counts})")
    if problems:
        raise PackagingError(
            "The outputs come from a partial run: " + "; ".join(problems) + ". "
            "Run `pubmed-llm-extraction run` (no --max-papers) and package again."
        )


def build(root: Path = ROOT, dist: Path = DIST) -> tuple[Path, int]:
    missing = [o for o in OUTPUTS if not (root / o).exists()]
    if missing:
        raise PackagingError(
            f"Missing {', '.join(missing)} - run `pubmed-llm-extraction run` first."
        )
    assert_complete_run(root / "output/run_metadata.json")

    files = code_files(root) + [root / o for o in OUTPUTS]
    assert_no_secrets(files, configured_api_key(root))

    dist.mkdir(exist_ok=True)
    bundle = dist / f"{ARCHIVE_NAME}.zip"
    with ZipFile(bundle, "w", ZIP_DEFLATED) as archive:
        for path in files:
            archive.write(path, Path(ARCHIVE_NAME) / path.relative_to(root))
    return bundle, len(files)


def main() -> None:
    try:
        bundle, n_files = build()
    except PackagingError as exc:
        sys.exit(f"Refusing to package: {exc}")
    print(f"{bundle.relative_to(ROOT)}: {n_files} files")


if __name__ == "__main__":
    main()
