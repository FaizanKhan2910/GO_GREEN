import time

import runpy


def purge(tmp_path) -> int:
    namespace = runpy.run_path("scripts/purge.py", run_name="purge_module")
    return namespace["purge"](tmp_path)


def test_purge(tmp_path) -> None:
    folder = tmp_path / "old"
    folder.mkdir()
    old_time = time.time() - 31 * 86400
    import os
    os.utime(folder, (old_time, old_time))
    assert purge(tmp_path) == 1
