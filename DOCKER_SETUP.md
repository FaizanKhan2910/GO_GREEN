# Docker & Environment Setup — Prisehat Green Space Intelligence

## 1. Architecture Overview

The application runs as a unified Python 3.11 FastAPI + static dashboard container (`service`) paired with a daily retention cleanup container (`purge`) sharing a single built image (`prisehat-green:latest`), a dedicated bridge network (`prisehat-net`), and a persistent Docker volume (`prisehat-storage:/app/storage`) that stores both analysis image/PDF artifacts and the migrated SQLite database (`prisehat.db`).

- **Single image build:** `service` builds `prisehat-green:latest` from `Dockerfile`; `purge` reuses `prisehat-green:latest` (`pull_policy: never`) and waits until `service` passes its HTTP `/health` check (`depends_on: service: condition: service_healthy`).
- **ARM64 & x86_64 compatibility:** `Dockerfile` installs `build-essential`, `libgl1`, `libglib2.0-0`, `libgdal-dev`, and `libgeos-dev` so `rasterio==1.4.3` compiles cleanly on Apple Silicon (`linux/aarch64`) when prebuilt wheels are unavailable.
- **No secrets baked into images:** `.dockerignore` excludes `.env`, `.venv`, `storage/`, and cache directories; runtime configuration is injected via `env_file: .env`.

---

## 2. Quick Start Commands

### Configure environment
```bash
cp .env.example .env
# Edit .env and set API_KEYS to a strong secret (e.g. python3 -c "import secrets; print(secrets.token_urlsafe(32))")
```

### Build and start all services
```bash
docker compose up --build
```

Open the interactive dashboard at `http://localhost:8000/`.

### Stop all services
```bash
docker compose down
```

### Inspect live logs
```bash
docker compose logs -f
# Or inspect a specific service:
docker compose logs -f service
docker compose logs -f purge
```

### Check container health
```bash
docker compose ps
curl -s http://localhost:8000/health
```

---

## 3. Local Non-Docker Execution (`.venv`)

If Docker Desktop is unavailable or host disk space is low:
```bash
python3.11 -m venv .venv
.venv/bin/pip install -r requirements.txt -e .
cp .env.example .env
set -a && source .env && set +a && .venv/bin/uvicorn prisehat_green.api.main:app --reload
```

---

## 4. Troubleshooting Disk Space on macOS Docker Desktop

During builds on macOS, ensure at least **5–10 GB** of free host SSD space before running `docker compose up --build`. If Docker Desktop hits an `input/output error` while unpacking layers:
1. Free host SSD space.
2. Restart Docker Desktop.
3. Run `docker system prune -af` to clear stale build layers, then run `docker compose up --build`.
