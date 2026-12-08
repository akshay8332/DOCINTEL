# AWS SQS job queue

This is Step 6 on AWS. Epoch-3, threshold 0.50, `line-block-v2`, and `stack-v1` stay unchanged.

SQS is the AWS stand-in for local Redis. Do **not** create ElastiCache.

Cost: SQS is request-priced. Fargate still bills while desired count is 1.

## 1. Scale the API down when idle

```text
aws ecs update-service --cluster default --service docile-34af --desired-count 0 --region ap-southeast-2
```

## 2. Queue

Queue URL (already created):

```text
https://sqs.ap-southeast-2.amazonaws.com/160885279922/docintel-invoice-jobs
```

Visibility timeout should be **15 minutes**. Long poll **20 seconds**.

## 3. Task role

`docintel-ecs-task-role` needs S3 read on the checkpoint prefix **and**:

```json
{
  "Version": "2012-10-17",
  "Statement": [
    {
      "Effect": "Allow",
      "Action": [
        "sqs:SendMessage",
        "sqs:ReceiveMessage",
        "sqs:DeleteMessage",
        "sqs:GetQueueAttributes",
        "sqs:GetQueueUrl"
      ],
      "Resource": "arn:aws:sqs:ap-southeast-2:160885279922:docintel-invoice-jobs"
    }
  ]
}
```

Keep **Task execution role** = `ecsTaskExecutionRole`.

## 4. One container (API + worker)

Two Fargate containers do **not** share `/tmp`. The image entrypoint starts the SQS worker **in the same process tree** as uvicorn when `DOCINTEL_JOB_BACKEND=sqs`.

On Express **`docile-34af`** / task definition **Main**:

| Name | Value |
|---|---|
| `DOCINTEL_JOB_BACKEND` | `sqs` |
| `DOCINTEL_SQS_QUEUE_URL` | `https://sqs.ap-southeast-2.amazonaws.com/160885279922/docintel-invoice-jobs` |
| `DOCINTEL_AWS_REGION` | `ap-southeast-2` |
| `DOCINTEL_S3_CHECKPOINT_URI` | `s3://docilebucket/models/epoch-3/epoch-3` |
| `DOCINTEL_CHECKPOINT_DIR` | `/models` |
| `DOCINTEL_FROZEN_CHECKPOINT` | `epoch-3` |
| `DOCINTEL_INVOICE_DB_URL` | `sqlite:////tmp/docintel.db` |
| `DOCINTEL_STORAGE_ROOT` | `/tmp/uploads` |
| `DOCINTEL_INFERENCE_MODE` | `auto` |
| `DOCINTEL_DEVICE` | `cpu` |

Leave **Command / Entry point empty** so the image uses `api_entrypoint.sh`. Do **not** keep a second `worker` container unless both share a volume.

## 5. Deploy loop

1. Push code (includes SQS + `huggingface-hub>=2.4` pin)
2. Actions → **Deploy API image to ECR** → tag `latest`
3. Update Express **`docile-34af`** to pull that image
4. Desired count **1**
5. Wait for `/health` → `inference_mode: real`
6. Process one PDF from the local UI with `VITE_API_URL` set to the Application URL
7. Confirm SQS **sent / received / deleted** ≥ 1 and invoice **completed**
8. Desired count **0**

## 6. Main logs to look for

```text
starting SQS worker in-process (DOCINTEL_JOB_BACKEND=sqs)
worker listening on SQS https://sqs.ap-southeast-2.amazonaws.com/160885279922/docintel-invoice-jobs
processing invoice <id>
```
