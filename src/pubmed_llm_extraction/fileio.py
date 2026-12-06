"""Crash-safe file output shared by the CSV writer, the LLM cache and the Excel workbook."""

import os
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path


def _current_umask() -> int:
    mask = os.umask(0)
    os.umask(mask)
    return mask


# Permissions a normally created file gets (e.g. 0644). mkstemp creates 0600 files, which would
# make outputs written by the Docker container (as root) unreadable for the user on the host.
_DEFAULT_FILE_MODE = 0o666 & ~_current_umask()  # read once, at import, while single-threaded


class OutputLockedError(Exception):
    """An output file could not be replaced, typically because it is open in Excel (Windows)."""

    def __init__(self, path: Path):
        super().__init__(
            f"Cannot write {path}: the file is open in another program (e.g. Excel). "
            "Close it and run again."
        )
        self.path = path


@contextmanager
def atomic_output(path: Path) -> Iterator[Path]:
    """Yield a temporary path next to `path`; move it into place only if the block succeeds.

    Readers never see a half-written file, and a failed write leaves the old file untouched. The
    temporary name is unique, so concurrent writers (a CLI run next to an API job) cannot collide.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    os.close(handle)
    tmp = Path(tmp_name)
    try:
        yield tmp
        os.chmod(tmp, _DEFAULT_FILE_MODE)
        try:
            os.replace(tmp, path)
        except PermissionError as exc:
            raise OutputLockedError(path) from exc
    finally:
        tmp.unlink(missing_ok=True)


def write_text_atomic(path: Path, text: str) -> None:
    with atomic_output(path) as tmp:
        tmp.write_text(text, encoding="utf-8")
