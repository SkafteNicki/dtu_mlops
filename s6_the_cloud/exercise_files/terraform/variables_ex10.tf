variable "gcp_project_id" {
  description = "The GCP project ID (set it in terraform.tfvars)"
  type        = string
}

variable "region" {
  description = "The GCP region for resources"
  type        = string
  default     = "europe-west1"
}

variable "bucket_suffix" {
  description = "Suffix of the data bucket name (the project ID is prepended)"
  type        = string
  default     = "iac-data"
}

variable "repository_id" {
  description = "The ID of the Artifact Registry repository"
  type        = string
  default     = "iac-docker-repo"
}
