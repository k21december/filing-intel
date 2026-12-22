# Compute: ECR repo, Lambda role, log group, Lambda, disabled schedule.
terraform {
  required_version = "~> 1.9.0"
  required_providers {
    aws = { source = "hashicorp/aws", version = "= 6.27.0" }
  }
}

provider "aws" {
  region = "us-east-1"
  default_tags { tags = { project = "filing-intel" } }
}

variable "bucket" { default = "filing-intel-38d1bbd7" }
variable "image_tag" { default = "placeholder" }
# Phase 5 values live in phase5.auto.tfvars.json (written by scripts/lambda_deploy.sh and
# scripts/latency_window.sh, committed). Empty deadline = Lambda is a no-op.
variable "memory_mb" { default = 1536 } # sized from results/phase5/memory_bench.json
variable "deadline_utc" { default = "" }
variable "window_start_utc" { default = "" }
# A cron with a year field bounds the window inside AWS: it can only fire during those hours,
# so the window starts and ends even if no local process is alive (see README, Phase 5 deviations).
variable "schedule_expression" { default = "rate(1 minute)" }
variable "create_lambda" {
  description = "false on the first apply: the Lambda needs an image in ECR that only exists after the repo does"
  default     = true
}

data "aws_caller_identity" "me" {}

locals {
  name       = "filing-intel-scorer"
  log_group  = "/aws/lambda/${local.name}"
  bucket_arn = "arn:aws:s3:::${var.bucket}"
}

resource "aws_ecr_repository" "this" {
  name                 = "filing-intel"
  image_tag_mutability = "IMMUTABLE"
  force_delete         = true
  image_scanning_configuration { scan_on_push = true }
}

resource "aws_ecr_lifecycle_policy" "this" {
  repository = aws_ecr_repository.this.name
  policy = jsonencode({ rules = [
    { rulePriority = 1, description = "untagged images expire after 1 day",
      selection    = { tagStatus = "untagged", countType = "sinceImagePushed", countUnit = "days", countNumber = 1 },
    action = { type = "expire" } },
    { rulePriority = 2, description = "keep only the newest image",
      selection    = { tagStatus = "any", countType = "imageCountMoreThan", countNumber = 1 },
    action = { type = "expire" } },
  ] })
}

resource "aws_iam_role" "lambda" {
  name = "filing-intel-lambda"
  assume_role_policy = jsonencode({ Version = "2012-10-17", Statement = [{
    Effect = "Allow", Principal = { Service = "lambda.amazonaws.com" }, Action = "sts:AssumeRole"
  }] })
}

resource "aws_iam_role_policy" "lambda" {
  name = "filing-intel-lambda"
  role = aws_iam_role.lambda.id
  policy = jsonencode({ Version = "2012-10-17", Statement = [
    { Effect = "Allow", Action = ["logs:CreateLogStream", "logs:PutLogEvents"],
    Resource = "arn:aws:logs:us-east-1:${data.aws_caller_identity.me.account_id}:log-group:/aws/lambda/filing-intel*" },
    { Effect = "Allow", Action = ["s3:GetObject", "s3:PutObject"], Resource = "${local.bucket_arn}/*" },
    # lets a missing state/seen.json come back as NoSuchKey instead of AccessDenied
    { Effect = "Allow", Action = ["s3:ListBucket"], Resource = local.bucket_arn,
    Condition = { StringLike = { "s3:prefix" = ["state/*"] } } },
    # past DEADLINE_UTC the Lambda switches its own schedule off (guard #2 next to the watchdog)
    { Effect = "Allow", Action = ["events:DisableRule"], Resource = aws_cloudwatch_event_rule.schedule.arn },
  ] })
}

# The bot's IAM policy cannot call logs:DescribeLogGroups (it needs Resource "*"),
# and the aws provider uses it to read aws_cloudwatch_log_group back. So the
# group is created/deleted with CLI calls scoped to its own ARN; the gate checks
# its project tag directly. Tradeoff: terraform plan can't see drift on it.
resource "terraform_data" "log_group" {
  input = local.log_group
  provisioner "local-exec" {
    interpreter = ["bash", "-c"]
    command     = <<-EOT
      set -e
      aws logs create-log-group --log-group-name ${self.input} --tags project=filing-intel 2>/tmp/fi-lg.err ||
        grep -q ResourceAlreadyExists /tmp/fi-lg.err
      aws logs tag-log-group --log-group-name ${self.input} --tags project=filing-intel
      aws logs put-retention-policy --log-group-name ${self.input} --retention-in-days 7
    EOT
  }
  provisioner "local-exec" {
    when        = destroy
    interpreter = ["bash", "-c"]
    command     = "aws logs delete-log-group --log-group-name ${self.input} 2>/tmp/fi-lg.err || grep -q ResourceNotFound /tmp/fi-lg.err"
  }
}

resource "aws_lambda_function" "scorer" {
  count         = var.create_lambda ? 1 : 0
  function_name = local.name
  role          = aws_iam_role.lambda.arn
  package_type  = "Image"
  image_uri     = "${aws_ecr_repository.this.repository_url}:${var.image_tag}"
  architectures = ["x86_64"]
  memory_size   = var.memory_mb
  timeout       = 60
  # No reserved concurrency: this account's limit is 10 and AWS keeps 10 unreserved,
  # so reserving 1 is rejected. Overlap stays small anyway: rate(1 minute) + 60 s timeout.
  environment {
    variables = {
      FI_BUCKET        = var.bucket
      DEADLINE_UTC     = var.deadline_utc
      WINDOW_START_UTC = var.window_start_utc
    }
  }
  logging_config {
    log_format = "Text"
    log_group  = terraform_data.log_group.output
  }
  depends_on = [aws_iam_role_policy.lambda]
}

# A failed scheduled run is not retried; the next tick covers it.
resource "aws_lambda_function_event_invoke_config" "scorer" {
  count                  = var.create_lambda ? 1 : 0
  function_name          = aws_lambda_function.scorer[0].function_name
  maximum_retry_attempts = 0
}

resource "aws_cloudwatch_event_rule" "schedule" {
  name                = "filing-intel-schedule"
  schedule_expression = var.schedule_expression
  state               = "DISABLED" # enabled only for the Phase 5 latency window
}

resource "aws_cloudwatch_event_target" "scorer" {
  count = var.create_lambda ? 1 : 0
  rule  = aws_cloudwatch_event_rule.schedule.name
  arn   = aws_lambda_function.scorer[0].arn
}

resource "aws_lambda_permission" "events" {
  count         = var.create_lambda ? 1 : 0
  statement_id  = "filing-intel-schedule"
  action        = "lambda:InvokeFunction"
  function_name = aws_lambda_function.scorer[0].function_name
  principal     = "events.amazonaws.com"
  source_arn    = aws_cloudwatch_event_rule.schedule.arn
}

output "ecr_url" { value = aws_ecr_repository.this.repository_url }
