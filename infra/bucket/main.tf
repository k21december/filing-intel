# Data store. Separate root from app/ so `make destroy` can tear down compute
# without deleting the bucket name (see README "Two Terraform roots").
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

resource "aws_s3_bucket" "this" {
  bucket = var.bucket
}

resource "aws_s3_bucket_public_access_block" "this" {
  bucket                  = aws_s3_bucket.this.id
  block_public_acls       = true
  block_public_policy     = true
  ignore_public_acls      = true
  restrict_public_buckets = true
}

resource "aws_s3_bucket_server_side_encryption_configuration" "this" {
  bucket = aws_s3_bucket.this.id
  rule {
    apply_server_side_encryption_by_default { sse_algorithm = "AES256" }
    bucket_key_enabled = false
    # AWS now blocks SSE-C on new buckets by default; state it so plan shows no drift.
    blocked_encryption_types = ["SSE-C"]
  }
}

resource "aws_s3_bucket_lifecycle_configuration" "this" {
  bucket = aws_s3_bucket.this.id
  rule {
    id     = "expire-raw-30d"
    status = "Enabled"
    filter { prefix = "raw/" }
    expiration { days = 30 }
  }
}

output "bucket" { value = aws_s3_bucket.this.id }
output "bucket_arn" { value = aws_s3_bucket.this.arn }
