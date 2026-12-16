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
}

resource "google_compute_instance" "vm" {
  name         = var.instance_name
  machine_type = var.machine_type
  zone         = var.zone

  boot_disk {
    initialize_params {
      image = "debian-cloud/debian-12" # an image family, always resolves to the latest Debian 12 image
      size  = 10                       # GB
    }
  }

  network_interface {
    network = "default"
    access_config {
      # Ephemeral public IP
    }
  }
}
