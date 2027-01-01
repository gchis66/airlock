# storage.tf: what has to exist before the app can run.
#
#   ECR        where the container image is kept
#   DynamoDB   sessions, conversations and counters
#   SSM        the off switch

# ---------------------------------------------------------------------------
# The container image
# ---------------------------------------------------------------------------

resource "aws_ecr_repository" "app" {
  name = local.name

  # A tag can never be moved to a different image. So "the image we tested"
  # and "the image that's running" are the same one if their tags match.
  image_tag_mutability = "IMMUTABLE"

  image_scanning_configuration {
    scan_on_push = true # reports known security holes in the image
  }
}

# Every deploy adds an image and storage is billed by size. Ten is enough to
# roll back a long way.
resource "aws_ecr_lifecycle_policy" "app" {
  repository = aws_ecr_repository.app.name

  policy = jsonencode({
    rules = [{
      rulePriority = 1
      description  = "Keep the 10 newest images"
      selection = {
        tagStatus   = "any"
        countType   = "imageCountMoreThan"
        countNumber = 10
      }
      action = { type = "expire" }
    }]
  })
}

# ---------------------------------------------------------------------------
# The three tables. The code that uses them is airlock/dynamo.py.
#
# Only key attributes are declared: DynamoDB doesn't need to hear about the
# rest. PAY_PER_REQUEST means no traffic, no charge for reads and writes.
# ---------------------------------------------------------------------------

# One item per visitor: their whole copy of the store, and its version number.
resource "aws_dynamodb_table" "sessions" {
  name         = "${local.name}-sessions"
  billing_mode = "PAY_PER_REQUEST"
  hash_key     = "session_id"

  attribute {
    name = "session_id"
    type = "S"
  }

  # DynamoDB deletes an item some time after the moment in this attribute.
  ttl {
    attribute_name = "expires_at"
    enabled        = true
  }
}

# LangGraph's saved conversations. The library decides these names, PK and SK
# included. If they don't match, every chat fails.
resource "aws_dynamodb_table" "checkpoints" {
  name         = "${local.name}-checkpoints"
  billing_mode = "PAY_PER_REQUEST"
  hash_key     = "PK"
  range_key    = "SK"

  attribute {
    name = "PK"
    type = "S"
  }

  attribute {
    name = "SK"
    type = "S"
  }

  ttl {
    attribute_name = "ttl"
    enabled        = true
  }
}

# The scoreboard and the daily spending meter. No TTL: the scoreboard is meant
# to last, and the meter adds one tiny item a day.
resource "aws_dynamodb_table" "counters" {
  name         = "${local.name}-counters"
  billing_mode = "PAY_PER_REQUEST"
  hash_key     = "id"

  attribute {
    name = "id"
    type = "S"
  }
}

# ---------------------------------------------------------------------------
# The off switch. airlock/limits.py reads it on every request.
# ---------------------------------------------------------------------------

resource "aws_ssm_parameter" "enabled" {
  name = "/${local.name}/enabled"
  type = "String"

  # Starts OFF. Tide opens when a person says so, not when a deploy finishes.
  # ("insecure" only means "not a secret", so the plan can show it.)
  insecure_value = "false"

  # Terraform creates the switch and people flip it. Without this, the next
  # apply would put the value above back, whatever a person had set it to.
  lifecycle {
    ignore_changes = [insecure_value]
  }
}
