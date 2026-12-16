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

# Vertex AI (now Gemini Enterprise Agent Platform): runtime identity for training jobs
resource "google_project_service" "vertex_ai_api" {
  service            = "aiplatform.googleapis.com"
  disable_on_destroy = false
}

resource "google_service_account" "vertex_training_sa" {
  account_id   = "vertex-ai-training-sa"
  display_name = "Vertex AI training jobs"
}

resource "google_storage_bucket_iam_member" "vertex_training_data" {
  bucket = google_storage_bucket.data.name
  role   = "roles/storage.objectAdmin"
  member = "serviceAccount:${google_service_account.vertex_training_sa.email}"
}

resource "google_project_iam_member" "vertex_training_logs" {
  project = var.gcp_project_id
  role    = "roles/logging.logWriter"
  member  = "serviceAccount:${google_service_account.vertex_training_sa.email}"
}

# Cloud Build: identity for builds that push images
resource "google_project_service" "cloud_build_api" {
  service            = "cloudbuild.googleapis.com"
  disable_on_destroy = false
}

resource "google_service_account" "cloud_build_sa" {
  account_id   = "cloud-build-sa"
  display_name = "Cloud Build builds"
}

resource "google_artifact_registry_repository_iam_member" "cloud_build_push" {
  location   = google_artifact_registry_repository.docker_repo.location
  repository = google_artifact_registry_repository.docker_repo.name
  role       = "roles/artifactregistry.writer"
  member     = "serviceAccount:${google_service_account.cloud_build_sa.email}"
}

resource "google_project_iam_member" "cloud_build_logs" {
  project = var.gcp_project_id
  role    = "roles/logging.logWriter"
  member  = "serviceAccount:${google_service_account.cloud_build_sa.email}"
}

# Cloud Run: identity the deployed application runs as
resource "google_project_service" "cloud_run_api" {
  service            = "run.googleapis.com"
  disable_on_destroy = false
}

resource "google_service_account" "cloud_run_sa" {
  account_id   = "cloud-run-sa"
  display_name = "Cloud Run services"
}

resource "google_storage_bucket_iam_member" "cloud_run_data" {
  bucket = google_storage_bucket.data.name
  role   = "roles/storage.objectViewer"
  member = "serviceAccount:${google_service_account.cloud_run_sa.email}"
}
