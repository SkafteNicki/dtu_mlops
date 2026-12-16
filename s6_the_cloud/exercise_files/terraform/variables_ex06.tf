variable "gcp_project_id" {
  description = "The GCP project ID (set it in terraform.tfvars)"
  type        = string
}

variable "region" {
  description = "The GCP region for resources"
  type        = string
  default     = "europe-west1"
}

variable "zone" {
  description = "The GCP zone for zonal resources (europe-west1 has the zones b, c and d)"
  type        = string
  default     = "europe-west1-b"
}

variable "bucket_suffix" {
  description = "Suffix of the data bucket name (the project ID is prepended)"
  type        = string
  default     = "iac-data"
}

variable "instance_name" {
  description = "The name of the compute instance"
  type        = string
  default     = "iac-vm"
}

variable "machine_type" {
  description = "The machine type of the compute instance"
  type        = string
  default     = "e2-medium"
}
