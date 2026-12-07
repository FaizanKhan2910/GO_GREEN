from pathlib import Path

from prisehat_green.storage.local import LocalStorage


def test_local_storage(tmp_path: Path) -> None:
    storage = LocalStorage(tmp_path)
    storage.save("id", "result.json", b"{}")
    assert storage.exists("id", "result.json")
    assert storage.read("id", "result.json") == b"{}"
    assert "id" in storage.list_ids()
