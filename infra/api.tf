# api.tf: the public URL.
#
# A REST API and not the newer, cheaper HTTP API, because only REST APIs can
# stream a response.

resource "aws_api_gateway_rest_api" "app" {
  name = local.name

  # A regional endpoint allows 5 quiet minutes in a stream. The default
  # (edge) type gives up after 30 seconds.
  endpoint_configuration {
    types = ["REGIONAL"]
  }
}

# {proxy+} matches any path, ANY matches any method. FastAPI already knows the
# routes, so there's no second list here to keep in step with it.
resource "aws_api_gateway_resource" "proxy" {
  rest_api_id = aws_api_gateway_rest_api.app.id
  parent_id   = aws_api_gateway_rest_api.app.root_resource_id
  path_part   = "{proxy+}"
}

resource "aws_api_gateway_method" "proxy" {
  rest_api_id   = aws_api_gateway_rest_api.app.id
  resource_id   = aws_api_gateway_resource.proxy.id
  http_method   = "ANY"
  authorization = "NONE" # public on purpose: anyone may try to break it
}

# STREAMING NEEDS BOTH of the lines marked below, plus AWS_LWA_INVOKE_MODE in
# the Dockerfile.
resource "aws_api_gateway_integration" "proxy" {
  rest_api_id = aws_api_gateway_rest_api.app.id
  resource_id = aws_api_gateway_resource.proxy.id
  http_method = aws_api_gateway_method.proxy.http_method
  type        = "AWS_PROXY"

  # How API Gateway calls Lambda. Always POST, whatever the visitor sent.
  integration_http_method = "POST"

  # 1. The streaming version of Lambda's address, for the alias. Terraform
  #    offers this ready-made for a function but not for an alias.
  uri = join("", [
    "arn:aws:apigateway:us-east-1:lambda:path/2021-11-15/functions/",
    aws_lambda_alias.live.arn,
    "/response-streaming-invocations",
  ])

  # 2. Pass the reply on as it arrives.
  response_transfer_mode = "STREAM"

  # The default is 29 seconds. This matches the function's own timeout.
  timeout_milliseconds = 60000
}

# A deployment is a snapshot of everything above, and a stage serves one
# snapshot. Editing the API changes nothing for visitors until a new one is
# made, so changing any setting listed here triggers one.
resource "aws_api_gateway_deployment" "app" {
  rest_api_id = aws_api_gateway_rest_api.app.id

  triggers = {
    redeploy = sha1(jsonencode([
      aws_api_gateway_resource.proxy.path_part,
      aws_api_gateway_method.proxy.http_method,
      aws_api_gateway_method.proxy.authorization,
      aws_api_gateway_integration.proxy.uri,
      aws_api_gateway_integration.proxy.response_transfer_mode,
      aws_api_gateway_integration.proxy.timeout_milliseconds,
    ]))
  }

  # Make the new snapshot before removing the old one: no downtime.
  lifecycle {
    create_before_destroy = true
  }
}

resource "aws_api_gateway_stage" "live" {
  rest_api_id   = aws_api_gateway_rest_api.app.id
  deployment_id = aws_api_gateway_deployment.app.id
  stage_name    = "live"
}

# 5 requests a second for everyone together, with bursts of 10. Above that API
# Gateway answers 429 and Lambda isn't called.
resource "aws_api_gateway_method_settings" "all" {
  rest_api_id = aws_api_gateway_rest_api.app.id
  stage_name  = aws_api_gateway_stage.live.stage_name
  method_path = "*/*"

  settings {
    throttling_rate_limit  = 5
    throttling_burst_limit = 10
  }
}

# Lets this API, and no other, call the "live" alias. The app's role is about
# what Lambda may call. This is about who may call Lambda.
resource "aws_lambda_permission" "api" {
  statement_id  = "ApiGatewayCallsLive"
  action        = "lambda:InvokeFunction"
  function_name = aws_lambda_function.app.function_name
  qualifier     = aws_lambda_alias.live.name
  principal     = "apigateway.amazonaws.com"
  source_arn    = "${aws_api_gateway_rest_api.app.execution_arn}/*/*"
}
