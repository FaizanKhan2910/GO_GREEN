"""Build the static Netlify publish directory (dist/) from src/prisehat_green/web/."""

import json
import os
import shutil
from pathlib import Path


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    web_src = root / "src" / "prisehat_green" / "web"
    dist = root / "dist"
    if dist.exists():
        shutil.rmtree(dist)
    dist_web = dist / "web"
    shutil.copytree(
        web_src,
        dist_web,
        ignore=shutil.ignore_patterns("__init__.py", "__pycache__", "*.pyc"),
    )
    shutil.copy2(web_src / "index.html", dist / "index.html")

    config = {
        "apiBase": os.getenv("API_BASE", "").strip(),
        "apiKey": os.getenv("WEB_API_KEY", "").strip(),
    }
    (dist_web / "config.js").write_text(
        f"window.PRISEHAT_CONFIG={json.dumps(config)};\n",
        encoding="utf-8",
    )
    print(f"Built Netlify publish directory at {dist}")


if __name__ == "__main__":
    main()
