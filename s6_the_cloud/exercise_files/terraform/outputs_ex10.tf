output "bucket_name" {
  description = "The name of the created storage bucket"
  value       = google_storage_bucket.data.name
}

output "bucket_url" {
  description = "The GCS URL of the bucket"
  value       = "gs://${google_storage_bucket.data.name}"
}

output "bucket_location" {
  description = "The location of the bucket"
  value       = google_storage_bucket.data.location
}

output "artifact_registry_location" {
  description = "The location of the Artifact Registry repository"
  value       = google_artifact_registry_repository.docker_repo.location
}

output "artifact_registry_id" {
  description = "The ID of the Artifact Registry repository"
  value       = google_artifact_registry_repository.docker_repo.repository_id
}

output "artifact_registry_url" {
  description = "The URL to use as image prefix when pushing and pulling images"
  value       = google_artifact_registry_repository.docker_repo.registry_uri
}
