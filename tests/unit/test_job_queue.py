"""Redis job enqueue helpers (no live Redis required)."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

from docintel.services.job_queue import enqueue_invoice_job, enqueue_sqs_job, parse_job_payload


def test_parse_job_payload_requires_invoice_id():
    assert parse_job_payload('{"invoice_id":"abc","action":"process"}')["invoice_id"] == "abc"
    with pytest.raises(ValueError):
        parse_job_payload("{}")


def test_enqueue_invoice_job_lpush():
    fake = MagicMock()
    with patch.dict("sys.modules", {"redis": MagicMock()}):
        import redis as redis_mod

        redis_mod.Redis.from_url.return_value = fake
        enqueue_invoice_job(
            redis_url="redis://localhost:6379/0",
            queue_name="docintel:invoice-jobs",
            invoice_id="inv-1",
        )
    fake.lpush.assert_called_once()
    args = fake.lpush.call_args[0]
    assert args[0] == "docintel:invoice-jobs"
    assert "inv-1" in args[1]


def test_start_processing_redis_enqueues(tmp_path):
    from docintel.schemas.config import AppSettings
    from docintel.services.address_pipeline import AddressPipeline
    from docintel.services.invoice_service import InvoiceService
    from docintel.database.session import make_session_factory

    settings = AppSettings(
        storage_root=tmp_path / "uploads",
        checkpoint_dir=tmp_path / "checkpoints",
        invoice_db_url="sqlite:///" + (tmp_path / "db.sqlite").as_posix(),
        process_inline=False,
        job_backend="redis",
        redis_url="redis://localhost:6379/0",
    )
    service = InvoiceService(make_session_factory(settings.invoice_db_url), settings, AddressPipeline(settings))
    with patch("docintel.services.job_queue.enqueue_invoice_job") as enqueue:
        service.start_processing("inv-99")
    enqueue.assert_called_once()
    assert enqueue.call_args.kwargs["invoice_id"] == "inv-99"


def test_enqueue_sqs_job_send_message():
    fake = MagicMock()
    with patch.dict("sys.modules", {"boto3": MagicMock()}):
        import boto3 as boto3_mod

        boto3_mod.client.return_value = fake
        enqueue_sqs_job(
            queue_url="https://sqs.ap-southeast-2.amazonaws.com/123/docintel-invoice-jobs",
            invoice_id="inv-2",
            region="ap-southeast-2",
        )
    fake.send_message.assert_called_once()
    kwargs = fake.send_message.call_args.kwargs
    assert kwargs["QueueUrl"].endswith("docintel-invoice-jobs")
    assert "inv-2" in kwargs["MessageBody"]


def test_start_processing_sqs_enqueues(tmp_path):
    from docintel.schemas.config import AppSettings
    from docintel.services.address_pipeline import AddressPipeline
    from docintel.services.invoice_service import InvoiceService
    from docintel.database.session import make_session_factory

    settings = AppSettings(
        storage_root=tmp_path / "uploads",
        checkpoint_dir=tmp_path / "checkpoints",
        invoice_db_url="sqlite:///" + (tmp_path / "db.sqlite").as_posix(),
        process_inline=False,
        job_backend="sqs",
        sqs_queue_url="https://sqs.ap-southeast-2.amazonaws.com/123/docintel-invoice-jobs",
        aws_region="ap-southeast-2",
    )
    service = InvoiceService(make_session_factory(settings.invoice_db_url), settings, AddressPipeline(settings))
    with patch("docintel.services.job_queue.enqueue_sqs_job") as enqueue:
        service.start_processing("inv-88")
    enqueue.assert_called_once()
    assert enqueue.call_args.kwargs["invoice_id"] == "inv-88"
