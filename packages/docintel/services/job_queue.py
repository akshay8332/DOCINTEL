"""Enqueue invoice processing jobs. Redis locally; SQS on AWS."""

from __future__ import annotations

import json
import logging
from typing import Any

logger = logging.getLogger(__name__)

QUEUE_DEFAULT = "docintel:invoice-jobs"


def enqueue_invoice_job(*, redis_url: str, queue_name: str, invoice_id: str) -> None:
    """Push one process job. The worker runs InvoiceService.run_job."""
    try:
        import redis
    except ImportError as exc:  # pragma: no cover - install path
        raise RuntimeError(
            "redis is required for DOCINTEL_JOB_BACKEND=redis. pip install redis"
        ) from exc

    client = redis.Redis.from_url(redis_url, decode_responses=True)
    payload = json.dumps({"invoice_id": invoice_id, "action": "process"})
    client.lpush(queue_name, payload)
    logger.info("enqueued invoice job %s on %s", invoice_id, queue_name)


def enqueue_sqs_job(*, queue_url: str, invoice_id: str, region: str = "") -> None:
    """Send one process job to SQS. The worker runs InvoiceService.run_job."""
    try:
        import boto3
    except ImportError as exc:  # pragma: no cover - install path
        raise RuntimeError(
            "boto3 is required for DOCINTEL_JOB_BACKEND=sqs. pip install boto3"
        ) from exc

    kwargs = {}
    if region:
        kwargs["region_name"] = region
    client = boto3.client("sqs", **kwargs)
    payload = json.dumps({"invoice_id": invoice_id, "action": "process"})
    client.send_message(QueueUrl=queue_url, MessageBody=payload)
    logger.info("enqueued invoice job %s on SQS", invoice_id)


def parse_job_payload(raw: str) -> dict[str, Any]:
    data = json.loads(raw)
    invoice_id = data.get("invoice_id")
    if not invoice_id or not isinstance(invoice_id, str):
        raise ValueError("job payload missing invoice_id")
    return data
