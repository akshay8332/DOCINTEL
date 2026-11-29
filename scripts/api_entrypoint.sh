#!/bin/sh
set -eu
# Download the checkpoint in the background so the HTTP port opens immediately.
# App Runner health checks fail if nothing listens while S3 sync is still running.
python /app/scripts/fetch_checkpoint.py &
exec uvicorn docintel.api.main:app --host 0.0.0.0 --port 8080
