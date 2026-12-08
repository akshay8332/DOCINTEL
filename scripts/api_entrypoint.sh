#!/bin/sh
set -eu
# Download the checkpoint in the background so the HTTP port opens immediately.
# App Runner / ECS health checks fail if nothing listens while S3 sync is still running.
python /app/scripts/fetch_checkpoint.py &

# When SQS is configured, run the worker in this same container so it shares
# /tmp SQLite and uploads with the API. A second Fargate container cannot see them.
backend="${DOCINTEL_JOB_BACKEND:-thread}"
if [ "$backend" = "sqs" ]; then
  echo "starting SQS worker in-process (DOCINTEL_JOB_BACKEND=sqs)"
  python -m docintel.workers.process_job &
fi

exec uvicorn docintel.api.main:app --host 0.0.0.0 --port 8080
