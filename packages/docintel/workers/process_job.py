"""Queue worker: Redis locally, SQS on AWS. Calls InvoiceService.run_job.

Does not train. Does not change epoch-3.
"""

from __future__ import annotations

import logging
import signal
import sys
import time

from docintel.database.session import make_session_factory
from docintel.schemas.config import AppSettings
from docintel.services.address_pipeline import AddressPipeline
from docintel.services.invoice_service import InvoiceService
from docintel.services.job_queue import QUEUE_DEFAULT, parse_job_payload

logger = logging.getLogger(__name__)
_STOP = False


def _handle_stop(*_args: object) -> None:
    global _STOP
    _STOP = True


def build_service(settings: AppSettings | None = None) -> InvoiceService:
    active = settings or AppSettings()
    pipeline = AddressPipeline(active)
    return InvoiceService(make_session_factory(active.invoice_db_url), active, pipeline)


def run_once(service: InvoiceService, raw: str) -> None:
    data = parse_job_payload(raw)
    invoice_id = data["invoice_id"]
    logger.info("processing invoice %s", invoice_id)
    service.run_job(invoice_id)


def _run_redis(settings: AppSettings) -> int:
    redis_url = (settings.redis_url or "").strip()
    queue_name = (settings.redis_queue or QUEUE_DEFAULT).strip() or QUEUE_DEFAULT
    if not redis_url:
        logger.error("DOCINTEL_REDIS_URL is required for the Redis worker")
        return 1
    try:
        import redis
    except ImportError:
        logger.error("redis package is not installed")
        return 1

    client = redis.Redis.from_url(redis_url, decode_responses=True)
    service = build_service(settings)
    logger.info("worker listening on %s (%s)", queue_name, redis_url)

    while not _STOP:
        try:
            item = client.brpop(queue_name, timeout=2)
        except redis.RedisError as exc:
            logger.warning("redis error: %s; retrying", exc)
            time.sleep(2)
            continue
        if not item:
            continue
        _queue, raw = item
        try:
            run_once(service, raw)
        except Exception:  # noqa: BLE001 - keep the worker alive
            logger.exception("job failed: %s", raw)
    return 0


def _run_sqs(settings: AppSettings) -> int:
    queue_url = (settings.sqs_queue_url or "").strip()
    if not queue_url:
        logger.error("DOCINTEL_SQS_QUEUE_URL is required for the SQS worker")
        return 1
    try:
        import boto3
    except ImportError:
        logger.error("boto3 package is not installed")
        return 1

    kwargs = {}
    region = (settings.aws_region or "").strip()
    if region:
        kwargs["region_name"] = region
    client = boto3.client("sqs", **kwargs)
    service = build_service(settings)
    logger.info("worker listening on SQS %s", queue_url)

    while not _STOP:
        try:
            page = client.receive_message(
                QueueUrl=queue_url,
                MaxNumberOfMessages=1,
                WaitTimeSeconds=20,
                VisibilityTimeout=900,
            )
        except Exception as exc:  # noqa: BLE001 - keep the worker alive
            logger.warning("sqs receive error: %s; retrying", exc)
            time.sleep(2)
            continue
        for message in page.get("Messages") or []:
            raw = message.get("Body") or ""
            receipt = message.get("ReceiptHandle")
            try:
                run_once(service, raw)
                if receipt:
                    client.delete_message(QueueUrl=queue_url, ReceiptHandle=receipt)
            except Exception:  # noqa: BLE001 - keep the worker alive
                logger.exception("job failed: %s", raw)
    return 0


def main() -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )
    settings = AppSettings()
    signal.signal(signal.SIGINT, _handle_stop)
    signal.signal(signal.SIGTERM, _handle_stop)

    backend = (settings.job_backend or "thread").strip().lower()
    if backend == "sqs":
        code = _run_sqs(settings)
    elif backend in {"redis", "thread"}:
        # thread is only for the API process; the worker still needs Redis or SQS.
        code = _run_redis(settings)
    else:
        logger.error("unknown DOCINTEL_JOB_BACKEND=%s", backend)
        return 1

    logger.info("worker stopped")
    return code


if __name__ == "__main__":
    sys.exit(main())
