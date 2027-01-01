# outputs.tf: values you need after an apply.
#   terraform output -raw repository_url

output "repository_url" {
  description = "Where to push the container image"
  value       = aws_ecr_repository.app.repository_url
}

output "api_url" {
  description = "The public URL. /live is the stage name"
  value       = aws_api_gateway_stage.live.invoke_url
}
