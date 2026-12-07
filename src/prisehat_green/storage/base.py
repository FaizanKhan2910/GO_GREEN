"""Abstract storage interface."""

from abc import ABC, abstractmethod


class Storage(ABC):
    """Store and retrieve analysis files."""

    @abstractmethod
    def save(self, analysis_id: str, filename: str, data: bytes) -> None:
        """Save bytes under an analysis id."""

    @abstractmethod
    def read(self, analysis_id: str, filename: str) -> bytes:
        """Read bytes for an analysis id."""

    @abstractmethod
    def exists(self, analysis_id: str, filename: str) -> bool:
        """Check whether a file exists."""

    @abstractmethod
    def list_ids(self) -> list[str]:
        """List stored analysis ids."""
