# AWS SQS job queue

This is Step 6 on AWS. Epoch-3, threshold 0.50, `line-block-v2`, and `stack-v1` stay unchanged.

SQS is the AWS stand-in for local Redis. Do **not** create ElastiCache.

Cost: SQS is request-priced. The first 1 million requests per month are on the always-free allowance for accounts that can use SQS. Fargate still bills while desired count is 1.

## 1. Scale the API down (stop Fargate billing)

CloudShell or a machine with AWS CLI:

```text
aws ecs update-service --cluster default --service docile-34af --desired-count 0 --region ap-southeast-2
```

## 2. Create the queue (console)

Region: **Sydney (`ap-southeast-2`)**.

1. SQS → **Create queue**
2. Type: **Standard**
3. Name: `docintel-invoice-jobs`
4. Visibility timeout: **15 minutes** (OCR + inference can take several minutes)
5. Receive message wait time: **20 seconds**
6. Create
7. Copy the **URL** (starts with `https://sqs.ap-southeast-2.amazonaws.com/`)

## 3. Task role

The existing ECS **task role** (`docintel-ecs-task-role`) needs SQS on that queue:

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
      "Resource": "arn:aws:sqs:ap-southeast-2:YOUR_ACCOUNT_ID:docintel-invoice-jobs"
    }
  ]
}
```

Keep the S3 read policy already on that role.

## 4. Image and services

The API image must include this SQS code. After that:

1. GitHub Actions → **Deploy API image to ECR**
2. Redeploy `docile-34af` on the new `latest` image
3. Set on **both** the API service and a **worker** task:
   - `DOCINTEL_JOB_BACKEND=sqs`
   - `DOCINTEL_SQS_QUEUE_URL=<queue url>`
   - `DOCINTEL_AWS_REGION=ap-southeast-2`
4. Worker command: `python -m docintel.workers.process_job`  
   Same image as the API. Do not start uvicorn on the worker.
5. Both need the S3 checkpoint env vars and the task role.

The worker must share the same SQLite volume as the API if they are one task. On two Fargate tasks, SQLite on `/tmp` is **not** shared. For this learning slice, run the worker **in the same task** as a sidecar, or keep one task and start the worker beside uvicorn in the entrypoint. Do not give API and worker separate SQLite files.

## 5. Verify

1. Scale desired count to 1
2. Upload and process an invoice
3. Worker logs: `processing invoice <id>`
4. Invoice status becomes `completed`

Scale back to 0 when finished.
