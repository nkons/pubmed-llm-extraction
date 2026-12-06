"""The release packaging script (scripts/package.py)."""

import importlib.util
import json
import zipfile
from pathlib import Path

import pytest

SCRIPT = Path(__file__).parents[1] / "scripts" / "package.py"
spec = importlib.util.spec_from_file_location("package", SCRIPT)
package = importlib.util.module_from_spec(spec)
spec.loader.exec_module(package)


@pytest.fixture
def project(tmp_path: Path, monkeypatch) -> Path:
    """A minimal project tree with complete outputs."""
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "code.py").write_text("print('hi')")
    (tmp_path / "README.md").write_text("readme")
    (tmp_path / ".env").write_text("LLM_API_KEY=secret-key-123\n")
    output = tmp_path / "output"
    output.mkdir()
    for name in ("papers.csv", "entities.csv", "visual_analysis.xlsx"):
        (output / name).write_text("data")
    metadata = {"papers": 169, "total_found": 169, "max_papers": None, "status_counts": {"ok": 169}}
    (output / "run_metadata.json").write_text(json.dumps(metadata))
    return tmp_path


def test_builds_one_archive_without_the_env_file(project):
    bundle, n_files = package.build(project, project / "dist")

    assert bundle.name == "pubmed-llm-extraction.zip"
    with zipfile.ZipFile(bundle) as archive:
        names = archive.namelist()
    assert sorted(names) == sorted(
        [
            "pubmed-llm-extraction/README.md",
            "pubmed-llm-extraction/src/code.py",
            "pubmed-llm-extraction/output/papers.csv",
            "pubmed-llm-extraction/output/entities.csv",
            "pubmed-llm-extraction/output/run_metadata.json",
            "pubmed-llm-extraction/output/visual_analysis.xlsx",
        ]
    )
    assert n_files == len(names)
    assert not any(name.endswith(".env") for name in names)


def test_refuses_files_containing_the_api_key(project):
    (project / "src" / "leak.py").write_text("KEY = 'secret-key-123'")
    with pytest.raises(package.PackagingError, match="leak.py contains the LLM API key"):
        package.build(project, project / "dist")


@pytest.mark.parametrize(
    ("changes", "reason"),
    [
        ({"max_papers": 5, "papers": 5}, "max-papers"),
        ({"papers": 100}, "100 of 169"),
        ({"status_counts": {"ok": 160, "skipped": 9}}, "failed or were skipped"),
    ],
)
def test_refuses_outputs_of_a_partial_run(project, changes, reason):
    path = project / "output" / "run_metadata.json"
    path.write_text(json.dumps({**json.loads(path.read_text()), **changes}))
    with pytest.raises(package.PackagingError, match=reason):
        package.build(project, project / "dist")
