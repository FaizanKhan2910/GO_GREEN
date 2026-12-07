"""Local-disk storage implementation."""

from pathlib import Path

from .base import Storage


class LocalStorage(Storage):
    """Store files in a local storage directory."""

    def __init__(self, root: str | Path = "storage") -> None:
        """Initialize storage at the supplied root."""
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def save(self, analysis_id: str, filename: str, data: bytes) -> None:
        """Save bytes under an analysis id."""
        directory = self.root / analysis_id
        directory.mkdir(parents=True, exist_ok=True)
        (directory / filename).write_bytes(data)

    def read(self, analysis_id: str, filename: str) -> bytes:
        """Read bytes for an analysis id."""
        path = self.root / analysis_id / filename
        if not path.exists():
            raise FileNotFoundError(filename)
        return path.read_bytes()

    def exists(self, analysis_id: str, filename: str) -> bool:
        """Check whether a file exists."""
        return (self.root / analysis_id / filename).exists()

    def list_ids(self) -> list[str]:
        """List stored analysis ids."""
        return sorted(path.name for path in self.root.iterdir() if path.is_dir())
