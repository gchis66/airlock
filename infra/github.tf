# github.tf: what GitHub Actions may do in this account.
#
# Two roles, because the two jobs need very different things:
#
#   airlock-evals    any branch   call Haiku and Titan
#   airlock-deploy   main only    push an image, and point the app at it
#
# Neither can change permissions or create anything. That's why the pipeline
# doesn't run Terraform: a role that can create roles is close to an admin.

# GitHub as a source of identities. An account can only have one, and other
# repositories here use it too, so it's looked up and never managed here.
data "aws_iam_openid_connect_provider" "github" {
  url = "https://token.actions.githubusercontent.com"
}

locals {
  # How GitHub names this repository. The numbers are IDs that never change or
  # get reused, so nobody can take over a deleted name and be trusted here.
  github_repo = "repo:gchis66@20289810/airlock@1469515519"

  github_roles = {
    evals  = "${local.github_repo}:ref:refs/heads/*"
    deploy = "${local.github_repo}:ref:refs/heads/main"
  }
}

data "aws_iam_policy_document" "github_trust" {
  for_each = local.github_roles

  statement {
    actions = ["sts:AssumeRoleWithWebIdentity"]
    principals {
      type        = "Federated"
      identifiers = [data.aws_iam_openid_connect_provider.github.arn]
    }
    condition {
      test     = "StringEquals"
      variable = "token.actions.githubusercontent.com:aud"
      values   = ["sts.amazonaws.com"]
    }
    # Who's asking. Pull requests have a different name, so code from someone
    # else's fork can't use either role.
    condition {
      test     = "StringLike"
      variable = "token.actions.githubusercontent.com:sub"
      values   = [each.value]
    }
  }
}

resource "aws_iam_role" "github" {
  for_each = local.github_roles

  name               = "${local.name}-${each.key}"
  assume_role_policy = data.aws_iam_policy_document.github_trust[each.key].json
}

# ---------------------------------------------------------------------------
# Evals: the same two models the app uses, and nothing else. The evals keep
# the store in memory, so they never touch the live tables.
# ---------------------------------------------------------------------------

data "aws_iam_policy_document" "evals" {
  # Not the live app's action: the evals wait for whole replies, so they need
  # InvokeModel. The app streams, and needs InvokeModelWithResponseStream.
  statement {
    sid       = "Haiku"
    actions   = ["bedrock:InvokeModel"]
    resources = local.haiku_arns
  }

  statement {
    sid       = "Titan"
    actions   = ["bedrock:InvokeModel"]
    resources = [local.titan_arn]
  }
}

resource "aws_iam_role_policy" "evals" {
  name   = "evals"
  role   = aws_iam_role.github["evals"].id
  policy = data.aws_iam_policy_document.evals.json
}

# ---------------------------------------------------------------------------
# Deploy
# ---------------------------------------------------------------------------

data "aws_iam_policy_document" "deploy" {
  # "*" because this action has no narrower form. It only gets a login, and
  # the next statement decides which repository that login can use.
  statement {
    sid       = "LogInToEcr"
    actions   = ["ecr:GetAuthorizationToken"]
    resources = ["*"]
  }

  # The last two also let Lambda check, as this role, that the image exists.
  statement {
    sid = "PushImage"
    actions = [
      "ecr:BatchCheckLayerAvailability",
      "ecr:InitiateLayerUpload",
      "ecr:UploadLayerPart",
      "ecr:CompleteLayerUpload",
      "ecr:PutImage",
      "ecr:BatchGetImage",
      "ecr:GetDownloadUrlForLayer",
    ]
    resources = [aws_ecr_repository.app.arn]
  }

  # Code and aliases only. Without UpdateFunctionConfiguration it can't change
  # the function's role, its settings or its limits. ":*" is its versions and
  # aliases.
  statement {
    sid = "ReleaseVersion"
    actions = [
      "lambda:UpdateFunctionCode",
      "lambda:GetFunctionConfiguration",
      "lambda:GetAlias",
      "lambda:UpdateAlias",
    ]
    resources = [aws_lambda_function.app.arn, "${aws_lambda_function.app.arn}:*"]
  }

  statement {
    sid       = "TryStaging"
    actions   = ["lambda:InvokeFunction"]
    resources = [aws_lambda_alias.staging.arn]
  }
}

resource "aws_iam_role_policy" "deploy" {
  name   = "deploy"
  role   = aws_iam_role.github["deploy"].id
  policy = data.aws_iam_policy_document.deploy.json
}
