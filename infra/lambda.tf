# lambda.tf: the function that runs the container image.

# Lambda has to be allowed to read the image. The permission sits on the
# repository, not on the app's role: the app itself never touches ECR.
data "aws_iam_policy_document" "ecr_pull" {
  statement {
    sid     = "LambdaReadsImages"
    actions = ["ecr:BatchGetImage", "ecr:GetDownloadUrlForLayer"]
    principals {
      type        = "Service"
      identifiers = ["lambda.amazonaws.com"]
    }
  }
}

resource "aws_ecr_repository_policy" "app" {
  repository = aws_ecr_repository.app.name
  policy     = data.aws_iam_policy_document.ecr_pull.json
}

# Lambda would create this itself on the first request, but would then keep
# logs forever. Declaring it first is how we get to choose 14 days.
resource "aws_cloudwatch_log_group" "app" {
  name              = "/aws/lambda/${local.name}"
  retention_in_days = 14
}

resource "aws_lambda_function" "app" {
  function_name = local.name
  role          = aws_iam_role.app.arn
  package_type  = "Image"
  image_uri     = "${aws_ecr_repository.app.repository_url}:manual-1"
  architectures = ["x86_64"]

  # CPU comes with memory: 1024 MB is a bit over half a core. The app needs
  # about 140 MB, so the rest is there to make cold starts faster.
  memory_size = 1024
  timeout     = 60

  # At most 5 requests run at once. A hard limit on how fast anyone can spend.
  reserved_concurrent_executions = 5

  # Every change becomes a numbered version that can't be edited afterwards.
  publish = true

  environment {
    variables = {
      AIRLOCK_TABLES = local.name
    }
  }

  # CI ships new images between applies. Without this, the next apply would
  # put manual-1 back.
  lifecycle {
    ignore_changes = [image_uri]
  }

  depends_on = [aws_cloudwatch_log_group.app, aws_ecr_repository_policy.app]
}

# "live" is a name that points at one version. API Gateway only knows the
# name, so releasing or rolling back is moving a pointer: no rebuild.
#
# CI moves it, so Terraform leaves it alone. The catch: if you change memory
# or timeout above, a new version is published but "live" stays on the old one
# until the next deploy. Changes to the role apply right away, to every version.
resource "aws_lambda_alias" "live" {
  name             = "live"
  function_name    = aws_lambda_function.app.function_name
  function_version = aws_lambda_function.app.version

  lifecycle {
    ignore_changes = [function_version]
  }
}

# "staging" gets each new version first, so it can be tried before "live"
# moves. It isn't connected to API Gateway: only the pipeline calls it. It uses
# the same tables, spending cap and off switch as live.
resource "aws_lambda_alias" "staging" {
  name             = "staging"
  function_name    = aws_lambda_function.app.function_name
  function_version = aws_lambda_function.app.version

  lifecycle {
    ignore_changes = [function_version]
  }
}
