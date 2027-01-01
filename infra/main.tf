# main.tf: which versions to use, and where Terraform keeps its records.
#
# Run from this folder, signed in as an admin:
#   terraform init
#   terraform plan "-out=first.tfplan"
#   terraform apply first.tfplan

terraform {
  required_version = ">= 1.15"

  required_providers {
    aws = {
      source  = "hashicorp/aws"
      version = "~> 6.75"
    }
  }

  # The state file is Terraform's record of what it built. It lives in S3, so
  # losing this PC doesn't lose it. The bucket has versioning on, which is the
  # way back from a damaged state file. Terraform can't create this bucket
  # itself: it needs somewhere to write before it can create anything.
  backend "s3" {
    bucket       = "airlock-tfstate-gchis66"
    key          = "airlock.tfstate"
    region       = "us-east-1"
    use_lockfile = true # two applies at once would overwrite each other
  }
}

# No profile here, so the same code works for anyone. Your terminal chooses:
#   $env:AWS_PROFILE = "airlock-admin"
provider "aws" {
  region = "us-east-1"

  default_tags {
    tags = {
      Project   = "airlock"
      ManagedBy = "terraform"
    }
  }
}

locals {
  # The table prefix. The app reads the same value from AIRLOCK_TABLES.
  name = "airlock"
}
