"""Read preserved source as inert text for archived evidence verification only."""
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parents[1]


def source_bytes(relative):
    path = PurePosixPath(relative)
    if path.is_absolute() or ".." in path.parts or "\\" in str(relative) or ":" in str(relative):
        raise ValueError("Unsafe source path")
    archived = ROOT / "docs" / "historical_source" / (path.name + ".txt")
    if path.parent == PurePosixPath("code") and archived.is_file():
        return archived.read_bytes()
    return (ROOT / relative).read_bytes()
