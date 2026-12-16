terraform {
  required_providers {
    google = {
      source  = "hashicorp/google"
      version = "~> 8.0"
    }
  }
  required_version = ">= 1.10.0"
}

provider "google" {
  project = var.gcp_project_id
  region  = var.region
}

locals {
  # Project IDs are globally unique, so prefixing with it makes the bucket name unique too
  bucket_name = "${var.gcp_project_id}-${var.bucket_suffix}"
}

resource "google_storage_bucket" "data" {
  name          = local.bucket_name
  location      = "EU"
  force_destroy = true # convenient for the course, think twice before using it on buckets with real data

  uniform_bucket_level_access = true

  versioning {
    enabled = true
  }

  lifecycle {
    prevent_destroy = true
  }
}

# There is no reference from the repository to this resource, so we need an explicit depends_on below
resource "google_project_service" "artifact_registry_api" {
  service            = "artifactregistry.googleapis.com"
  disable_on_destroy = false
}

resource "google_artifact_registry_repository" "docker_repo" {
  location      = var.region
  repository_id = var.repository_id
  description   = "Docker repository for ML images"
  format        = "DOCKER"

  # Policies are only enforced when dry run is turned off
  cleanup_policy_dry_run = false

  cleanup_policies {
    id     = "delete-old-images"
    action = "DELETE"
    condition {
      tag_state  = "ANY"
      older_than = "2592000s" # 30 days
    }
  }

  # KEEP wins over DELETE, so the 5 newest versions survive even when they are older than 30 days
  cleanup_policies {
    id     = "keep-recent-images"
    action = "KEEP"
    most_recent_versions {
      keep_count = 5
    }
  }

  depends_on = [google_project_service.artifact_registry_api]
}
