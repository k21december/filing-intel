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
  image_tag_mutability = "MUTABLE"
  force_delete         = true
  image_scanning_configuration { scan_on_push = true }
}

resource "aws_ecr_lifecycle_policy" "this" {
  repository = aws_ecr_repository.this.name
  policy = jsonencode({ rules = [
    { rulePriority = 1, description = "untagged images expire after 1 day",
      selection = { tagStatus = "untagged", countType = "sinceImagePushed", countUnit = "days", countNumber = 1 },
    action = { type = "expire" } },
    { rulePriority = 2, description = "keep only the newest image",
      selection = { tagStatus = "any", countType = "imageCountMoreThan", countNumber = 1 },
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
  ] })
}

resource "aws_cloudwatch_log_group" "lambda" {
  name              = local.log_group
  retention_in_days = 7
}

resource "aws_lambda_function" "scorer" {
  count         = var.create_lambda ? 1 : 0
  function_name = local.name
  role          = aws_iam_role.lambda.arn
  package_type  = "Image"
  image_uri     = "${aws_ecr_repository.this.repository_url}:${var.image_tag}"
  architectures = ["x86_64"]
  memory_size   = 512
  timeout       = 60
  # Hard cap on parallel runs (cost + EDGAR politeness). Needs account concurrency > 10.
  reserved_concurrent_executions = 1
  environment { variables = { FI_BUCKET = var.bucket } }
  logging_config {
    log_format = "Text"
    log_group  = aws_cloudwatch_log_group.lambda.name
  }
  depends_on = [aws_iam_role_policy.lambda]
}

resource "aws_cloudwatch_event_rule" "schedule" {
  name                = "filing-intel-schedule"
  schedule_expression = "rate(1 minute)"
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
