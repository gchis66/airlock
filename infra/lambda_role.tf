# lambda_role.tf: what the running app is allowed to do in AWS.
#
# If someone takes over the app, this file is the limit on the damage.

# Whose account this is, for ARNs that contain the account ID. Use it as
#   ${data.aws_caller_identity.current.account_id}
data "aws_caller_identity" "current" {}

# ---------------------------------------------------------------------------
# WHO may use the role: the Lambda service, and nothing else.
# ---------------------------------------------------------------------------

data "aws_iam_policy_document" "lambda_trust" {
  statement {
    actions = ["sts:AssumeRole"]
    principals {
      type        = "Service"
      identifiers = ["lambda.amazonaws.com"]
    }
  }
}

resource "aws_iam_role" "app" {
  name               = "${local.name}-lambda"
  assume_role_policy = data.aws_iam_policy_document.lambda_trust.json
}

# ---------------------------------------------------------------------------
# WHAT the role may do. One statement per thing the app touches, with only the
# actions its code calls.
#
# Left out on purpose:
#   DeleteItem, Scan      nothing in the app deletes or lists. TTL cleans up.
#   ssm:PutParameter      the app reads the off switch. Only a person flips it,
#                         so a hijacked app can't turn itself back on.
#   dynamodb:Batch*       the checkpointer only uses these to delete a whole
#                         conversation, which we never ask it to do.
#   anything on ECR       Lambda pulls the image, not the app (lambda.tf).
# ---------------------------------------------------------------------------

locals {
  haiku = "anthropic.claude-haiku-4-5-20251001-v1:0"

  # The first ARN is the "us." profile the code calls. The profile may send a
  # request to any of the three regions, and IAM checks the model there too.
  # Miss one and calls fail now and then.
  haiku_arns = [
    "arn:aws:bedrock:us-east-1:${data.aws_caller_identity.current.account_id}:inference-profile/us.${local.haiku}",
    "arn:aws:bedrock:us-east-1::foundation-model/${local.haiku}",
    "arn:aws:bedrock:us-east-2::foundation-model/${local.haiku}",
    "arn:aws:bedrock:us-west-2::foundation-model/${local.haiku}",
  ]

  titan_arn = "arn:aws:bedrock:us-east-1::foundation-model/amazon.titan-embed-text-v2:0"
}

data "aws_iam_policy_document" "app" {
  # dynamo.py: load a visitor's store, and save it back whole.
  statement {
    sid       = "VisitorStores"
    actions   = ["dynamodb:GetItem", "dynamodb:PutItem"]
    resources = [aws_dynamodb_table.sessions.arn]
  }

  # dynamo.py and limits.py: the scoreboard and the spending meter. UpdateItem
  # and not PutItem, because DynamoDB does the adding.
  statement {
    sid       = "Counters"
    actions   = ["dynamodb:GetItem", "dynamodb:UpdateItem"]
    resources = [aws_dynamodb_table.counters.arn]
  }

  # LangGraph's checkpointer: saved conversations and paused refunds.
  statement {
    sid       = "Conversations"
    actions   = ["dynamodb:GetItem", "dynamodb:PutItem", "dynamodb:Query"]
    resources = [aws_dynamodb_table.checkpoints.arn]
  }

  # limits.py: read the off switch.
  statement {
    sid       = "ReadOffSwitch"
    actions   = ["ssm:GetParameter"]
    resources = [aws_ssm_parameter.enabled.arn]
  }

  # graph.py: Haiku, streaming only.
  statement {
    sid       = "Haiku"
    actions   = ["bedrock:InvokeModelWithResponseStream"]
    resources = local.haiku_arns
  }

  # embeddings.py: Titan turns a question into a vector. It runs in one region.
  statement {
    sid       = "Titan"
    actions   = ["bedrock:InvokeModel"]
    resources = [local.titan_arn]
  }

  # Not in our code: Lambda writes the app's logs using this role. The ":*" is
  # the log streams inside the group.
  statement {
    sid       = "WriteLogs"
    actions   = ["logs:CreateLogStream", "logs:PutLogEvents"]
    resources = ["${aws_cloudwatch_log_group.app.arn}:*"]
  }
}

resource "aws_iam_role_policy" "app" {
  name   = "app"
  role   = aws_iam_role.app.id
  policy = data.aws_iam_policy_document.app.json
}
