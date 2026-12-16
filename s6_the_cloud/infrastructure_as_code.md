![Logo](../figures/icons/opentofu.png){ align=right width="130"}

# Infrastructure as Code (IaC)

---

If you have worked through the previous two modules, [M20 on cloud setup](cloud_setup.md) and
[M21 on using cloud services](using_the_cloud.md), you should now have a basic understanding of how to use different
cloud services to support your machine learning pipeline. You will most likely have noticed that setting up and managing
cloud resources manually, either through the GCP web interface or the CLI, is both time-consuming and error-prone. This
is where Infrastructure as Code (IaC) comes into play. You can see it as the cloud version of what we did in module
[M6 on code structure](../s2_organisation_and_version_control/code_structure.md) for organizing and managing your
codebase. In that module, we learned how to use `cookiecutter` to create a project from a template, which provided a
standardized reusable structure. Similarly, IaC allows you to define and manage your cloud infrastructure using code,
enabling you to automate the provisioning, configuration, and management of cloud resources which can be reused also
in future projects.

In this module, we will explore how to use [OpenTofu](https://opentofu.org/), an open-source IaC tool, to define and
manage our cloud infrastructure. OpenTofu allows us to write declarative configuration files that describe the desired
state of our cloud resources. By using OpenTofu, we can automate the deployment and management of our cloud
infrastructure, making it easier to scale and maintain our machine learning pipelines.

!!! note "OpenTofu vs Terraform"

    If you have encountered Infrastructure as Code before, you have probably heard of
    [Terraform](https://www.terraform.io/), which has been the de facto standard for IaC for many years. In 2023,
    HashiCorp (the company behind Terraform) moved Terraform from an open-source license to the Business Source License
    (BSL), which restricts some commercial use. The community responded by forking Terraform into OpenTofu, which is
    today a Linux Foundation project that has been accepted into the CNCF (Cloud Native Computing Foundation).
    HashiCorp was later acquired by IBM (2025), but OpenTofu remains vendor neutral. OpenTofu also adds features that
    Terraform does not have, for example client-side [state encryption](#12-remote-state), which we will use later.
    Because OpenTofu is a fork, the syntax is compatible, the core concepts are unchanged, and most documentation and
    tutorials written for Terraform also apply to OpenTofu.

## A short introduction

The two core principles of Infrastructure as Code are **idempotency** and **declarative configuration**.

- **Idempotency**: This means that applying the same configuration multiple times will always result in the same
    infrastructure state. For example, if you define a compute instance in your configuration and apply it, running the
    apply command again will not create a duplicate instance but will ensure that the existing instance matches the
    defined configuration. This is highly related to the previous session on
    [reproducibility](../s3_reproducibility/README.md).

- **Declarative Configuration**: Instead of writing imperative commands to create and manage resources, you define the
    desired state of your infrastructure in configuration files. E.g. instead of writing
    `gcloud compute instances create ...`, you will instead be creating a `.tf` (tf=terraform) file that describes the
    desired state of your compute instance.

Alright, then how does it work? Your job as the MLOps engineer is to write configuration files that describe the
desired state of your cloud infrastructure. The files have the extension `.tf` and we will organize them in an
`infrastructure/` folder in the root of your project repository. A `.tf` file in general looks something like this:

```hcl
terraform {
  ...
}

provider "google" {
  ...
}

resource "google_compute_instance" "my_instance" {
  ...
}

data "google_compute_image" "my_image" {
  ...
}
```

In the beginning of the file, you define the `terraform` block which contains general settings for OpenTofu/Terraform.
It often includes which plugins (providers) you want to use and their versions. After that, you define one or more
`provider` blocks where you define which cloud provider you want to use (yes, you can define multiple providers).
Then you define the resources that you want to create. Each resource has a type (e.g. `google_compute_instance`)
and a name (e.g. `my_instance`). Inside the resource block, you define parameters that describe how you want the
resource to be configured. You can see this file as a way to structure all the `gcloud` commands you would have to run
manually to create the same resource. Finally, you can also define data sources which are read-only references to
existing things.

<figure markdown>
![Image](../figures/iac_workflow.svg){ width="800" }
<figcaption>
The OpenTofu workflow: the configuration (desired state) is compared against the state file and the real cloud
resources, which results in a plan that is then applied.
</figcaption>
</figure>

After writing your configuration files, you use the OpenTofu CLI to create the resources in your cloud account

```bash
tofu init  # first time setup, downloads the providers
tofu plan  # see what changes will be made
tofu apply  # apply the configuration
```

A side effect of applying the configuration is that OpenTofu creates a **state file** that keeps track of the current
state of your infrastructure. Running `tofu plan` again will compare the desired state (your configuration files) with
the current state (the state file and the real resources) and show the changes necessary to reach the desired state.
The plan uses a small set of symbols that you will see a lot:

| Symbol | Meaning                                                   |
| ------ | --------------------------------------------------------- |
| `+`    | A resource will be created                                |
| `~`    | A resource will be updated in-place                       |
| `-/+`  | A resource will be destroyed and created again (replaced) |
| `-`    | A resource will be destroyed                              |

An annotated example of what a plan can look like:

```text
  # google_storage_bucket.a will be created
  + resource "google_storage_bucket" "a" {            # + : new resource
      + name     = "my-project-a"
      + location = "EU"
    }

  # google_storage_bucket.b will be updated in-place
  ~ resource "google_storage_bucket" "b" {            # ~ : change without recreating
      ~ versioning {
          ~ enabled = false -> true
        }
    }

  # google_storage_bucket.c must be replaced
-/+ resource "google_storage_bucket" "c" {            # -/+ : destroy, then create
      ~ name = "my-project-c" -> "my-project-c2" # forces replacement
    }

  # google_storage_bucket.d will be destroyed
  - resource "google_storage_bucket" "d" {            # - : removed from the cloud
      - name = "my-project-d" -> null
    }

Plan: 2 to add, 1 to change, 2 to destroy.
```

!!! warning "Keep state file secure"

    The state file can contain sensitive information (such as database passwords) and should be kept secure. When
    working in teams, it is recommended to store the state file in a remote backend (like Google Cloud Storage) rather
    than locally on your machine. We will do exactly that at the end of this module.

## ❔ Exercises

All commands in the exercises below should be run from the `infrastructure/` folder in your project repository unless
stated otherwise. The complete solution files for some of the exercises can be found in the
[exercise_files/terraform](https://github.com/SkafteNicki/dtu_mlops/tree/main/s6_the_cloud/exercise_files/terraform)
folder.

### 1. Install OpenTofu

1. Start by installing OpenTofu on your local machine by following the instructions in the
    [official documentation](https://opentofu.org/docs/intro/install/). Verify the installation by running

    ```bash
    tofu --version
    ```

### 2. Provider setup

1. Create a folder called `infrastructure/` in the root of your project repository and add a `main.tf` file to it with
    the following content (replace `<your-project-id>` with the ID of your GCP project, you can find it with
    `gcloud config get-value project`):

    ```hcl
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
      project = "<your-project-id>"
      region  = "europe-west1"
    }
    ```

    and then initialize the OpenTofu configuration by running

    ```bash
    tofu init
    ```

    you should see something like this:

    ```bash
    ❯ tofu init

    Initializing the backend...

    Initializing provider plugins...
    - Finding hashicorp/google versions matching "~> 8.0"...
    - Installing hashicorp/google v8.7.0...
    - Installed hashicorp/google v8.7.0 (signed, key ID 0C0AF313E5FD9F80)
    ...
    ```

    !!! note "Add OpenTofu files to .gitignore"

        Running `tofu init` creates a `.terraform` directory that contains the downloaded provider plugins. This
        directory can be large and should not be committed to version control. Add the following to your `.gitignore`
        file:

        ```text
        .terraform/
        *.tfstate
        *.tfstate.*
        terraform.tfvars
        ```

        The `.terraform.lock.hcl` file, however, **should** be committed as it locks provider versions for
        reproducibility.

    Look at the code in the `main.tf` file, can you find the relevant information/documentation on the internet to
    understand what it does? Additionally, running `tofu init` has created a file in your folder, what is the purpose of
    this file?

    ??? success "Solution"

        Even though we are using OpenTofu, most information we need is still found in the Terraform documentation or the
        provider documentation. For example, to read about the requirements block, you can go to this link:

        <https://opentofu.org/docs/language/providers/requirements/>

        The relevant documentation for the Google Cloud provider, including all the resources it can create, can be
        found here:

        <https://registry.terraform.io/providers/hashicorp/google/latest/docs>

        Finally, the `tofu init` command has created a `.terraform.lock.hcl` file that locks the *exact* version of the
        provider plugins being used (`~> 8.0` means "any 8.x version"). This ensures that the same versions are used
        across different machines and this file should therefore be committed to version control.

### 3. Your first resource

1. Let's begin the process of creating resources. To begin with, let's create a simple GCP bucket. Add the following
    code to your `main.tf` file (again replacing `<your-project-id>`):

    ```hcl
    resource "google_storage_bucket" "data" {
      name          = "<your-project-id>-iac-data"
      location      = "EU"
      force_destroy = true

      uniform_bucket_level_access = true

      versioning {
        enabled = true
      }
    }
    ```

    Bucket names are global across all of Google Cloud, which is why we prefix it with the project ID (which is itself
    globally unique). Run `tofu plan` to see what changes will be made. If everything looks good, e.g. your plan should
    return `Plan: 1 to add, 0 to change, 0 to destroy.`, then run `tofu apply` to create the bucket. Run
    `gcloud storage ls` to verify that the bucket was created. Also check out the `terraform.tfstate` file that was
    created, what information does it contain?

    ??? success "Solution"

        The generated state file will look something like this:

        ```json
        {
          "version": 4,
          "terraform_version": "1.13.1",
          "serial": 2,
          "resources": [
            {
              "type": "google_storage_bucket",
              "name": "data",
              "instances": [
                {
                  "attributes": {
                    "id": "my-project-iac-data",
                    "name": "my-project-iac-data",
                    "project": "my-project",
                    "location": "EU",
                    "storage_class": "STANDARD",
                    "versioning": [{ "enabled": true }],
                    "force_destroy": true,
                    "self_link": "https://www.googleapis.com/storage/v1/b/my-project-iac-data"
                  }
                }
              ]
            }
          ]
        }
        ```

        In very simple terms it answers the question: "what did I create, where is it, and what does it look like right
        now?". Importantly, you will see that when you run `tofu apply` again after a change, a
        `terraform.tfstate.backup` file will be created as a backup of the previous state.

### 4. Variables

1. Next, let's make our configuration a little more flexible. Instead of hardcoding everything in the `main.tf` file,
    we can use variables. Create a new file called `variables.tf` in the `infrastructure/` folder with the following
    content:

    ```hcl
    variable "gcp_project_id" {
      description = "The GCP project ID"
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
    ```

    Notice that `gcp_project_id` has **no default**: every student has their own project, so the value must be provided
    by you. Update your `main.tf` file to use the variables. We use a `locals` block to derive the (globally unique)
    bucket name from the project ID:

    ```hcl
    provider "google" {
      project = var.gcp_project_id
      region  = var.region
    }

    locals {
      bucket_name = "${var.gcp_project_id}-${var.bucket_suffix}"
    }

    resource "google_storage_bucket" "data" {
      name          = local.bucket_name
      location      = "EU"
      force_destroy = true

      uniform_bucket_level_access = true

      versioning {
        enabled = true
      }
    }
    ```

    Provide the project ID by creating a `terraform.tfvars` file (this file is automatically loaded) with the content

    ```hcl
    gcp_project_id = "<your-project-id>"
    ```

    This file is already in your `.gitignore`. To help your team members (and your future self) it is common to commit
    a template instead, `terraform.tfvars.example`, that shows which values need to be set:

    ??? example "terraform.tfvars.example"

        ```hcl linenums="1" title="infrastructure/terraform.tfvars.example"
        --8<-- "s6_the_cloud/exercise_files/terraform/terraform.tfvars.example"
        ```

    Run `tofu plan` and verify that no changes are needed, because the configuration still describes the same bucket.
    Then try the following two experiments (do **not** apply them):

    1. Change the region without editing any file: `tofu plan -var="region=us-central1"`

    2. Change the bucket name: `tofu plan -var="bucket_suffix=iac-data-v2"`

    What do you see in the two cases, and can you explain why they behave differently?

    ??? success "Solution"

        1. Changing the region gives `No changes`. The `region` in the provider block is only a *default* for
            resources that do not specify their own location. Our bucket has `location = "EU"` hard-coded, so the
            region is never used by it. For a resource without an explicit location, changing the region would show up
            in the plan.

            Changing the provider `project` would, on the other hand, affect the bucket, because the bucket lives in
            a project (a new project would mean replacement or an error).

        2. Changing the bucket name results in a plan with the `-/+` symbol, saying that the bucket
            `must be replaced`, with `name` marked `# forces replacement`. Some attributes (like the bucket name)
            cannot be changed on an existing resource. The only way to "rename" is to delete the old bucket and create a
            new one, which for a bucket with data would mean losing the data. This is why you should always read the
            plan carefully before typing `yes`.

### 5. Outputs

1. Now that we have created a bucket, let's learn how OpenTofu can output information from our infrastructure.
    Outputs are useful for extracting values from your created resources, such as URLs, IPs, or resource names.
    Create a new file called `outputs.tf` in the `infrastructure/` folder and add the following content:

    ```hcl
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
    ```

    Run `tofu apply` again to see the outputs. Even though no infrastructure changes are needed, OpenTofu will display
    the output values. You can also retrieve outputs later without applying changes by running:

    ```bash
    tofu output  # all outputs
    tofu output bucket_url  # a specific output
    tofu output -raw bucket_url  # without quotes, useful in scripts
    ```

    Try accessing a specific output value and verify that it matches the bucket you created.

    ??? success "Solution"

        After running `tofu apply`, you should see output similar to:

        ```text
        Apply complete! Resources: 0 added, 0 changed, 0 destroyed.

        Outputs:

        bucket_location = "EU"
        bucket_name = "my-project-iac-data"
        bucket_url = "gs://my-project-iac-data"
        ```

        The `-raw` flag is the one you want when using outputs in shell commands, e.g.
        `gcloud storage ls $(tofu output -raw bucket_url)`. We will use this a lot in the following exercises.

### 6. A virtual machine

1. Next, try to figure out how to provision a virtual machine. The
    [precise configuration](https://registry.terraform.io/providers/hashicorp/google/latest/docs/resources/compute_instance)
    you can determine yourself, but your VM should be a cheap `e2-medium` in the zone `europe-west1-b`. Add it to your
    configuration, use variables where appropriate, and create outputs to extract important information about the
    instance (e.g. name, internal and external IP address and a command for connecting to it). Apply the configuration
    and connect to the VM with SSH to verify that it works.

    !!! tip "Zones"

        Resources like VMs are *zonal*, so they need a zone and not only a region. Be careful with the zone name:
        `europe-west1` has the zones `b`, `c` and `d` but no zone `a`. List the zones with
        `gcloud compute zones list --filter="region:europe-west1"`.

    ??? success "Solution"

        The complete files after this exercise are shown below. New compared to the previous exercise are the
        `zone`, `instance_name` and `machine_type` variables, the `google_compute_instance` resource and four new
        outputs. Notice that we use an image *family* (`debian-cloud/debian-12`), which always resolves to the newest
        image of that family. Pinning a dated image name would break the day that image is deprecated.

        ??? example "main_ex06.tf"

            ```hcl linenums="1" title="infrastructure/main.tf"
            --8<-- "s6_the_cloud/exercise_files/terraform/main_ex06.tf"
            ```

        ??? example "variables_ex06.tf"

            ```hcl linenums="1" title="infrastructure/variables.tf"
            --8<-- "s6_the_cloud/exercise_files/terraform/variables_ex06.tf"
            ```

        ??? example "outputs_ex06.tf"

            ```hcl linenums="1" title="infrastructure/outputs.tf"
            --8<-- "s6_the_cloud/exercise_files/terraform/outputs_ex06.tf"
            ```

        Run `tofu plan` and `tofu apply` to create the instance, and then connect to it:

        ```bash
        $(tofu output -raw ssh_command)
        ```

    !!! note "What about GPUs?"

        This VM is CPU-only. A VM with a GPU additionally needs a `guest_accelerator` block, a `scheduling` block with
        `on_host_maintenance = "TERMINATE"` (GPU VMs cannot be live-migrated) and a Deep Learning VM image family with
        the drivers installed. See the
        [GPU documentation](https://docs.cloud.google.com/compute/docs/gpus/create-vm-with-gpus) for details.

2. Now delete the VM again, but without running any `gcloud` command. Remove the `google_compute_instance` resource
    block from `main.tf` (together with the outputs that reference it) and run `tofu apply`. What does the plan say?

    ??? success "Solution"

        The plan says `Plan: 0 to add, 0 to change, 1 to destroy.` and after confirming, the VM is gone. This is
        what *declarative* means: you do not tell OpenTofu to delete the VM, you change the desired state to "no VM",
        and OpenTofu figures out what it needs to do. If you forget to remove the outputs, `tofu plan` fails with an
        error because they refer to a resource that no longer exists, which is a nice demonstration that OpenTofu
        understands the relations between your resources. You can also delete the now unused `zone`, `instance_name` and
        `machine_type` variables.

### 7. State and dependencies

1. It is a good idea to get to know how you can inspect and manage what OpenTofu is tracking. Start by examining your
    state by running:

    ```bash
    tofu state list  # all resources in the state
    tofu state show google_storage_bucket.data  # details of a single resource
    ```

    OpenTofu also knows how your resources depend on each other. Whenever one resource *references* another one
    (e.g. `google_storage_bucket.data.name`), OpenTofu automatically knows that the referenced resource must be
    created first (and destroyed last). This is called an **implicit dependency**, and it is the reason why you almost
    never need to specify the order yourself. You can visualize the dependencies with

    ```bash
    tofu graph
    ```

    which outputs the graph in the DOT format. If you have [Graphviz](https://graphviz.org/) installed you can render it
    with `tofu graph | dot -Tsvg > graph.svg`. The figure below shows a simplified graph for the Artifact Registry and
    Cloud Build resources that we will create in the next exercises. Can you tell from the graph in which order the
    resources are created, and which dependencies had to be declared explicitly?

    <figure markdown>
    ![Image](../figures/iac_dependency_graph.svg){ width="800" }
    <figcaption>
    A dependency graph. Arrows point from a resource to what it depends on.
    </figcaption>
    </figure>

    ??? success "Solution"

        The API enablement and the service account are created first and in parallel (OpenTofu does this by default for
        anything that does not depend on each other). Next comes the repository, which has to wait for the API, and the
        IAM binding that lets the service account push to the repository is created last, because it references both of
        them. When destroying, the order is reversed. The `depends_on` edge is the only explicit dependency: it is
        needed because the repository does not reference the API resource, so OpenTofu cannot discover the relation by
        itself. All the other edges are implicit and come from references.

2. Accidentally destroying a bucket with data is painful. OpenTofu can protect you against this with the `lifecycle`
    meta-argument. Add the following to your bucket resource and run `tofu apply` (it only changes the
    configuration, so no changes to the cloud resources are expected):

    ```hcl
    resource "google_storage_bucket" "data" {
      ...
      lifecycle {
        prevent_destroy = true
      }
    }
    ```

    Then run `tofu destroy`. This command destroys everything that is managed by your configuration. What happens?

    ??? success "Solution"

        OpenTofu refuses with an error saying that the instance cannot be destroyed because
        `lifecycle.prevent_destroy` is set. `tofu destroy` is what you use at the end of this module to remove
        everything, and it asks for confirmation before it does anything. The protection is only a seat belt however:
        if you delete the whole resource block from your configuration the `lifecycle` setting is gone with it and
        the bucket would be destroyed. We will leave `prevent_destroy` on until the clean-up exercise.

### 8. Drift

1. Infrastructure is not always only changed through code. Someone (maybe you, in a hurry) changes something in the
    cloud console or with `gcloud`. The real infrastructure then no longer matches your configuration and state, which
    is called **drift**. Let's create some. Disable versioning on the bucket outside of OpenTofu:

    ```bash
    gcloud storage buckets update $(tofu output -raw bucket_url) --no-versioning
    ```

    Now run `tofu plan`. What do you see? Then think about the two ways to resolve it: `tofu apply` and
    `tofu apply -refresh-only`. What is the difference, and when would you choose each?

    ??? success "Solution"

        On every `plan`, OpenTofu first refreshes the state by reading the real resources. It will detect that
        versioning is disabled and, since your configuration says `enabled = true`, show an update-in-place:

        ```text
        ~ resource "google_storage_bucket" "data" {
            ~ versioning {
                ~ enabled = false -> true
              }
          }

        Plan: 0 to add, 1 to change, 0 to destroy.
        ```

        - `tofu apply` makes reality match your **configuration**: versioning is turned on again. Choose this when the
            change was a mistake or should not have been made by hand. The configuration is the source of truth.
        - `tofu apply -refresh-only` makes the **state** match reality and does not change any cloud resources. Choose
            this when the manual change is something you want to keep. Be aware that your configuration still says
            `enabled = true`, so the next normal plan will want to revert it. To make the change permanent, you also
            need to update the configuration.

        Run `tofu apply` to restore versioning before continuing.

### 9. Importing existing resources

1. In M21 you created resources by hand, e.g. the bucket you used for data version control. These resources are not in
    your OpenTofu state, so OpenTofu does not know about them. Instead of deleting and recreating them (which would
    destroy your data), we can **import** them. Find the name of your M21 data bucket with `gcloud storage ls`. Create
    a new file `import.tf` in the `infrastructure/` folder:

    ```hcl
    import {
      to = google_storage_bucket.dvc
      id = "<name-of-your-m21-bucket>"
    }
    ```

    and let OpenTofu write the matching configuration for you (the output file must not exist already):

    ```bash
    tofu plan -generate-config-out=generated.tf
    ```

    This creates `generated.tf` with a `google_storage_bucket.dvc` resource with the current values of the bucket.
    Clean up the generated configuration: remove arguments that you do not care about or that are just defaults, and
    keep the important ones such as `name`, `location`, `storage_class`, `uniform_bucket_level_access` and `versioning`.
    Also add `lifecycle { prevent_destroy = true }`. Rerun `tofu plan` until it shows only
    `Plan: 1 to import, 0 to add, 0 to change, 0 to destroy.` and then run `tofu apply`. Finally, move the resource
    to `main.tf` and delete `generated.tf`. The `import` block can stay or be removed after a successful import.

    !!! warning "Careful with `force_destroy` on imported buckets"

        If you set `force_destroy = true` on a bucket that contains real data, `tofu destroy` (or removing the resource)
        will delete the bucket **and all objects in it**. Leave it at the default (`false`) for data buckets and use
        `prevent_destroy` as a second line of protection.

    ??? success "Solution"

        A cleaned up configuration can look like this (your values will differ):

        ```hcl
        resource "google_storage_bucket" "dvc" {
          name                        = "<name-of-your-m21-bucket>"
          location                    = "EUROPE-WEST1"
          storage_class               = "STANDARD"
          uniform_bucket_level_access = true

          lifecycle {
            prevent_destroy = true
          }
        }
        ```

        If the plan shows `~` changes for the imported resource, your cleaned up configuration differs from what
        exists in the cloud. Either adjust the configuration to match, or accept the change if it is intended. The goal
        is that importing causes no changes to the existing resource. Importing works for most resources, the import ID
        format is listed at the bottom of the provider documentation page of each resource.

2. (Optional) Import also the Artifact Registry repository that you created in M21. The import ID has the format
    `projects/<project-id>/locations/<region>/repositories/<repository-name>`.

### 10. Artifact Registry

In [M21 Using the Cloud - Artifact Registry section](using_the_cloud.md#artifact-registry), you manually created an
Artifact Registry repository for storing Docker container images. Let's now create one with OpenTofu.

1. Resources in GCP require the API of their service to be enabled. OpenTofu can do this too with the
    `google_project_service` resource. Add the following to your `main.tf` together with a repository resource. The
    repository does not refer to the API resource in any way, so OpenTofu cannot discover that it needs to wait for
    the API to be enabled. This is a case where you need an **explicit dependency** using `depends_on`:

    ```hcl
    resource "google_project_service" "artifact_registry_api" {
      service            = "artifactregistry.googleapis.com"
      disable_on_destroy = false
    }

    resource "google_artifact_registry_repository" "docker_repo" {
      location      = var.region
      repository_id = var.repository_id
      description   = "Docker repository for ML images"
      format        = "DOCKER"

      depends_on = [google_project_service.artifact_registry_api]
    }
    ```

    `disable_on_destroy = false` means that destroying the resource will not disable the API again, which could break
    other things that use it. Add a `repository_id` variable (default `iac-docker-repo`) to your `variables.tf`, and
    add outputs for the repository `location`, its `repository_id` and its URL. Check the
    [provider documentation](https://registry.terraform.io/providers/hashicorp/google/latest/docs/resources/artifact_registry_repository)
    for a computed attribute that contains the URL you can use for pushing images.

    ??? success "Solution"

        The `registry_uri` attribute contains the full URL, e.g. `europe-west1-docker.pkg.dev/<project>/<repository>`:

        ```hcl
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
        ```

2. Run `tofu plan`, which should show 2 resources to add, then `tofu apply`, and verify with `gcloud` that the
    repository exists and that its URL matches the output:

    ```bash
    gcloud artifacts repositories list --location=$(tofu output -raw artifact_registry_location)
    tofu output artifact_registry_url
    ```

3. (Optional) Test the registry by pushing an image. We will use it again later:

    ```bash
    gcloud auth configure-docker $(tofu output -raw artifact_registry_location)-docker.pkg.dev
    REPO_URL=$(tofu output -raw artifact_registry_url)
    docker tag busybox ${REPO_URL}/busybox:latest
    docker push ${REPO_URL}/busybox:latest
    gcloud artifacts docker images list ${REPO_URL}
    ```

4. Images pile up in a registry and cost storage. Can you figure out how to configure the repository with **cleanup
    policies** that delete images older than 30 days, but always keep the 5 most recent versions? Look at the
    `cleanup_policies` block in the provider documentation, and think about what happens if the two policies
    conflict.

    ??? success "Solution"

        The policies are blocks inside the *existing* repository resource (declaring a second repository resource with
        the same ID would fail). Each policy needs an `id`, and the policies are only enforced when
        `cleanup_policy_dry_run = false`:

        ```hcl
        resource "google_artifact_registry_repository" "docker_repo" {
          ...
          cleanup_policy_dry_run = false

          cleanup_policies {
            id     = "delete-old-images"
            action = "DELETE"
            condition {
              tag_state  = "ANY"
              older_than = "2592000s" # 30 days
            }
          }

          cleanup_policies {
            id     = "keep-recent-images"
            action = "KEEP"
            most_recent_versions {
              keep_count = 5
            }
          }
        }
        ```

        When a version matches both a DELETE and a KEEP policy, **KEEP wins**. The result is that images older than 30
        days are deleted, except for the 5 most recent versions. Read more in the
        [cleanup policy documentation](https://docs.cloud.google.com/artifact-registry/docs/repositories/cleanup-policy).
        You can see the policies on the repository with `gcloud artifacts repositories describe`.

        The files after this exercise are:

        ??? example "main_ex10.tf"

            ```hcl linenums="1" title="infrastructure/main.tf"
            --8<-- "s6_the_cloud/exercise_files/terraform/main_ex10.tf"
            ```

        ??? example "variables_ex10.tf"

            ```hcl linenums="1" title="infrastructure/variables.tf"
            --8<-- "s6_the_cloud/exercise_files/terraform/variables_ex10.tf"
            ```

        ??? example "outputs_ex10.tf"

            ```hcl linenums="1" title="infrastructure/outputs.tf"
            --8<-- "s6_the_cloud/exercise_files/terraform/outputs_ex10.tf"
            ```

### 11. Service accounts and IAM

<figure markdown>
![Image](../figures/iac_architecture.svg){ width="800" }
<figcaption>
The resources and identities we will create in this exercise and how they relate to each other.
</figcaption>
</figure>

Sooner or later you will run into permission errors in GCP. Before we create anything, we need a little theory about
the three kinds of identities that are involved when running things in the cloud:

- **Runtime identity**: the service account (SA) that a workload *runs as*. Your code in a training job, a deployed
    Cloud Run service or the steps of a build use this identity when they call other Google APIs. This is the identity
    you control, and where least privilege matters: it should only be allowed to touch what the workload needs.
- **Service agents**: Google-managed service accounts that look like
    `service-<PROJECT_NUMBER>@serverless-robot-prod.iam.gserviceaccount.com`. Google services use these to do work on
    your behalf, for example the Cloud Run service agent is what pulls your container image from Artifact Registry.
    You do not create them and for images in the same project they already have the permissions they need.
    See the [documentation on service agents](https://docs.cloud.google.com/iam/docs/service-agents).
- **Submitter**: the human or CI system that creates the job or deploys the service. To start something that runs as
    a service account, the submitter needs the permission `iam.serviceAccounts.actAs` on that account, which is
    included in the role `roles/iam.serviceAccountUser`. Project owners (probably you) already have this.

Permissions are granted with IAM bindings. They can be set on a single **resource** (e.g. one bucket, with
`google_storage_bucket_iam_member`) or on the whole **project** (`google_project_iam_member`). Prefer the narrowest
scope that works. Use the `_iam_member` resources, which are *additive*: they only add one member to one role and leave
everything else alone. The `_iam_binding` (all members of one role) and `_iam_policy` (the entire policy) variants are
*authoritative*: they remove everything that is not in your configuration, which can lock you (or Google's own
services) out. Avoid them unless you really know that you need them.

1. **Vertex AI (now Gemini Enterprise Agent Platform) training.** In [M21](using_the_cloud.md#training) you ran
    custom training jobs on Vertex AI, using whatever default identity GCP gave to the job. We will now give the job a
    dedicated runtime identity.

    !!! note "Vertex AI is now Gemini Enterprise Agent Platform"

        Vertex AI was renamed to Gemini Enterprise Agent Platform in April 2026. The API (`aiplatform.googleapis.com`)
        and the `gcloud ai custom-jobs` commands are unchanged, and the documentation and this course still often use
        the old name.

    1. Add the following to `main.tf`: enable the API, create the service account, and grant it what a training job
        needs: read and write access to the data bucket (for data and for saving models via the mounted `/gcs/`
        folder) and the right to write logs.

        ```hcl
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
        ```

        There is no `depends_on` in this snippet: the IAM bindings refer to the service account and the bucket, which
        is enough for OpenTofu to order them. Notice that the SA does **not** get an `aiplatform` role: to *run as*
        a service account it does not need any. The permission to create the job belongs to the submitter, i.e. you.
        We also do not give it access to Artifact Registry. The container image is pulled by Vertex AI itself, and as
        the Google documentation states, you
        [cannot configure a custom service account to pull the image](https://docs.cloud.google.com/vertex-ai/docs/general/custom-service-account).

        !!! tip

            If `tofu apply` fails with an error saying that the service account does not exist right after creating
            it, wait a few seconds and run `tofu apply` again. IAM changes take a short while to propagate.

    2. Add an output with the email of the service account:

        ```hcl
        output "vertex_training_service_account_email" {
          description = "Use with --service-account in gcloud ai custom-jobs create"
          value       = google_service_account.vertex_training_sa.email
        }
        ```

        Run `tofu plan` (you should see 4 resources to add) and `tofu apply`. Verify the result:

        ```bash
        gcloud iam service-accounts list
        gcloud storage buckets get-iam-policy $(tofu output -raw bucket_url)
        ```

        You should see the new service account with the role `roles/storage.objectAdmin` on your bucket.

    3. Now run an actual job as this service account. The job below uses the busybox image that you pushed in exercise
        10 (push it now if you skipped that optional step), and simply writes a file to the bucket. Fill in the
        placeholders; the format of the config file is the same as in M21:

        === "CPU"

            ```yaml
            # config_cpu.yaml
            workerPoolSpecs:
                machineSpec:
                    machineType: n1-highmem-2
                replicaCount: 1
                containerSpec:
                    imageUri: <artifact_registry_url>/busybox:latest
                    command: ["sh", "-c"]
                    args: ["echo hello from vertex > /gcs/<bucket_name>/hello.txt"]
            ```

        === "GPU"

            ```yaml
            # config_gpu.yaml
            workerPoolSpecs:
                machineSpec:
                    machineType: n1-standard-8
                    acceleratorType: NVIDIA_TESLA_T4
                    acceleratorCount: 1
                replicaCount: 1
                containerSpec:
                    imageUri: <artifact_registry_url>/<your-training-image>:latest
            ```

        Use the CPU config unless you have GPU quota (see [M21](using_the_cloud.md#training)); the GPU tab is the
        format you would use for a real training image. Submit the job with the service account from the output:

        ```bash
        gcloud ai custom-jobs create \
            --region=europe-west1 \
            --display-name=iac-test-job \
            --service-account=$(tofu output -raw vertex_training_service_account_email) \
            --config=config_cpu.yaml
        ```

        Follow the progress with `gcloud ai custom-jobs list --region=europe-west1` (it can take a few minutes to
        provision the machine). When the job has succeeded, how can you verify that it really ran as your service
        account and had access to the bucket?

        ??? success "Solution"

            The file written by the job should be in your bucket, and the job description contains the service
            account that it ran as:

            ```bash
            gcloud storage ls $(tofu output -raw bucket_url)  # should list hello.txt
            gcloud ai custom-jobs describe <job-id> --region=europe-west1 --format="value(jobSpec.serviceAccount)"
            ```

            If the job fails with a permission error on the bucket, check the IAM policy of the bucket again.

2. **Cloud Build.** Builds triggered in M21 ran with a default build identity. Create a dedicated service account for
    builds with OpenTofu. Enable the Cloud Build API, create a service account `cloud-build-sa`, and give it the
    roles it needs to push images to your repository (on the repository only) and to write logs (project level).
    Output its email. Then update a `cloudbuild.yaml` and a trigger to make use of it. Hint: when a build runs as
    a user-specified service account, the build logs cannot go to the default logs bucket.

    ??? success "Solution"

        ```hcl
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

        output "cloud_build_service_account_email" {
          description = "Use with --service-account when creating Cloud Build triggers"
          value       = google_service_account.cloud_build_sa.email
        }
        ```

        The `artifactregistry.writer` role lets builds push (but not delete the repository), and it is granted on
        the repository only. Builds with a user-specified service account fail unless the `cloudbuild.yaml` sets where
        logs go, e.g. to Cloud Logging only (the role `logging.logWriter` is needed for that):

        ```yaml
        steps:
          - name: "gcr.io/cloud-builders/docker"
            args: ["build", "-t", "<artifact_registry_url>/my-image:latest", "."]
        images:
          - "<artifact_registry_url>/my-image:latest"
        options:
          logging: CLOUD_LOGGING_ONLY
        ```

        Finally, create the trigger with the `--service-account` flag (the person creating the trigger needs the
        `actAs` permission on the service account, which you have as project owner):

        ```bash
        gcloud builds triggers create github \
            --name="iac-trigger" \
            --repo-name="<my-repo>" \
            --repo-owner="<my-username>" \
            --branch-pattern="^main$" \
            --build-config="cloudbuild.yaml" \
            --service-account="projects/<project-id>/serviceAccounts/$(tofu output -raw cloud_build_service_account_email)"
        ```

        See the [documentation](https://docs.cloud.google.com/build/docs/securing-builds/configure-user-specified-service-accounts)
        for more on user-specified service accounts.

3. **Cloud Run.** In [M24](../s7_deployment/cloud_deployment.md#cloud-run) you will deploy an application to Cloud
    Run. Prepare a runtime identity for it: enable the Cloud Run API (`run.googleapis.com`), create a service account
    `cloud-run-sa` and let it read the objects in your data bucket (e.g. to load model weights). Add an output with
    its email. Think about what it needs for pulling the container image.

    ??? success "Solution"

        ```hcl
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

        output "cloud_run_service_account_email" {
          description = "Use with --service-account in gcloud run deploy"
          value       = google_service_account.cloud_run_sa.email
        }
        ```

        The service account needs nothing for pulling the image: that is done by the Cloud Run service agent. The SA is
        only the identity that *your application code* runs as, so it only gets the read-only access to the bucket.
        You will use it in M24 with the flag
        `--service-account=$(tofu output -raw cloud_run_service_account_email)` of `gcloud run deploy` (as the
        submitter you again need `actAs`, which project owners have).

4. To summarize, these are the service accounts we have created:

    | Service account | Runs | Roles | Why |
    | --------------- | ---- | ----- | --- |
    | `vertex-ai-training-sa` | Vertex AI training jobs | `storage.objectAdmin` (data bucket), `logging.logWriter` (project) | Read data, write models, write logs |
    | `cloud-build-sa` | Cloud Build builds | `artifactregistry.writer` (repository), `logging.logWriter` (project) | Push images, write logs |
    | `cloud-run-sa` | Cloud Run services | `storage.objectViewer` (data bucket) | Load model weights |

    ??? example "The complete files after this exercise"

        ??? example "main_ex11.tf"

            ```hcl linenums="1" title="infrastructure/main.tf"
            --8<-- "s6_the_cloud/exercise_files/terraform/main_ex11.tf"
            ```

        ??? example "variables_ex11.tf"

            ```hcl linenums="1" title="infrastructure/variables.tf"
            --8<-- "s6_the_cloud/exercise_files/terraform/variables_ex11.tf"
            ```

        ??? example "outputs_ex11.tf"

            ```hcl linenums="1" title="infrastructure/outputs.tf"
            --8<-- "s6_the_cloud/exercise_files/terraform/outputs_ex11.tf"
            ```

### 12. Remote state

So far the state has been a local file. That is a problem when working in a team: everyone needs the same up-to-date
state, and two people running `tofu apply` at the same time can corrupt it. The solution is a **remote backend**.
For GCP the natural choice is the `gcs` backend, which stores the state in a bucket and supports **state locking**, so
only one person can run `tofu apply` at a time. Everyone in your project group can then share the same state.

1. The bucket for the state cannot be created by the configuration that uses it for its state (a chicken-and-egg
    problem), so we create it out-of-band with `gcloud`. Versioning keeps old versions of the state around, which can
    save you if the state is damaged:

    ```bash
    gcloud storage buckets create gs://<your-project-id>-tfstate --location=EU --uniform-bucket-level-access
    gcloud storage buckets update gs://<your-project-id>-tfstate --versioning
    ```

    Then add a `backend` block to the `terraform` block in `main.tf`. Backend configuration cannot use variables, so the
    bucket name is written out:

    ```hcl
    terraform {
      backend "gcs" {
        bucket = "<your-project-id>-tfstate"
        prefix = "iac"
      }
      ...
    }
    ```

    Run `tofu init -migrate-state` and answer `yes` to copy your existing state to the bucket. Verify that the state
    is in the bucket with `gcloud storage ls gs://<your-project-id>-tfstate/iac/`, that `tofu plan` still reports no
    changes, and then delete the local `terraform.tfstate*` files. Teammates only need access to the bucket and
    to run `tofu init`.

2. (Optional) State files contain everything about your resources, so you may want them encrypted. This is one of the
    features OpenTofu has that Terraform does not. Add an `encryption` block to the `terraform` block, with the
    passphrase coming from a variable (never write the passphrase in a file that is committed):

    ```hcl
    variable "state_passphrase" {
      type      = string
      sensitive = true
    }

    terraform {
      encryption {
        key_provider "pbkdf2" "main" {
          passphrase = var.state_passphrase
        }
        method "aes_gcm" "main" {
          keys = key_provider.pbkdf2.main
        }
        method "unencrypted" "migrate" {}

        state {
          method = method.aes_gcm.main
          fallback {
            method = method.unencrypted.migrate # allows reading the existing, unencrypted state
          }
        }
      }
      ...
    }
    ```

    Provide a passphrase of at least 16 characters through the environment, e.g.
    `export TF_VAR_state_passphrase="<a-long-random-passphrase>"`, and run `tofu apply`. The state in the bucket is
    now encrypted. Remove the `fallback` block (and the `unencrypted` method) afterwards, and consider adding
    `enforced = true` to the `state` block, so that unencrypted state is never accepted. See the
    [documentation](https://opentofu.org/docs/language/state/encryption/) for the details.

    !!! warning "Do not lose the passphrase"

        If you lose the passphrase, you lose the state: there is no way to recover it. Store the passphrase in a
        password manager and share it with your team in a safe way.

### 13. Continuous integration

Infrastructure is code, so it deserves the same checks as the rest of your code.

1. Add local checks with pre-commit (see [M18 on pre-commit](../s5_continuous_integration/pre_commit.md)). Add the
    following local hooks to your `.pre-commit-config.yaml`. They require `tofu` to be installed and `tofu init` to have
    been run once in the folder:

    ```yaml
    repos:
      - repo: local
        hooks:
          - id: tofu-fmt
            name: tofu fmt
            entry: tofu fmt -check -recursive infrastructure
            language: system
            pass_filenames: false
            files: ^infrastructure/.*\.tf$
          - id: tofu-validate
            name: tofu validate
            entry: tofu -chdir=infrastructure validate
            language: system
            pass_filenames: false
            files: ^infrastructure/.*\.tf$
    ```

    Try it by breaking the formatting of one of your `.tf` files and commit. You can fix the formatting with
    `tofu fmt -recursive`.

2. Hooks can be skipped locally, so also run the same checks in GitHub Actions (see
    [M17 on GitHub actions](../s5_continuous_integration/github_actions.md)). Create a workflow file
    `.github/workflows/tofu.yaml` that runs on pull requests that touch the `infrastructure/` folder, sets up
    OpenTofu with the [`opentofu/setup-opentofu`](https://github.com/opentofu/setup-opentofu) action, and runs
    `tofu fmt -check`, `tofu init -backend=false` and `tofu validate`. The `-backend=false` flag means that the job does
    not need any credentials to your state bucket.

    ??? success "Solution"

        ```yaml linenums="1" title=".github/workflows/tofu.yaml"
        --8<-- "s6_the_cloud/exercise_files/terraform/tofu_ci.yaml"
        ```

        If you enabled state encryption in the previous exercise, also set `TF_VAR_state_passphrase` to a dummy value
        in the job's environment, because the encryption block is evaluated by `tofu init` even without a backend.

    !!! info "Advanced: running tofu plan in CI"

        Running `tofu plan` in CI is useful for reviewing infrastructure changes in pull requests, but then the job
        needs credentials to GCP. Do not store a service account key as a GitHub secret. The recommended way is
        [Workload Identity Federation](https://docs.cloud.google.com/iam/docs/workload-identity-federation), which lets
        GitHub Actions authenticate without long-lived keys, using the
        [`google-github-actions/auth`](https://github.com/google-github-actions/auth) action.

### 14. Clean up

1. Finally, let's clean up so that you do not get charged for anything. If you imported a resource that you want to
    keep (e.g. your M21 data bucket), first tell OpenTofu to forget about it, without deleting it:

    ```bash
    tofu state rm google_storage_bucket.dvc
    ```

    Then, for the bucket with `prevent_destroy`, change the setting to `false` (the value must be a literal) and run

    ```bash
    tofu destroy
    ```

    Review the list of resources and confirm. The APIs stay enabled (we set `disable_on_destroy = false`). If you
    created the state bucket in exercise 12, it was created manually, so remove it manually
    with `gcloud storage rm --recursive gs://<your-project-id>-tfstate`. Verify that nothing is left running:

    ```bash
    gcloud storage ls
    gcloud compute instances list
    gcloud artifacts repositories list
    gcloud iam service-accounts list
    ```

    The point of IaC is that you can now recreate everything with a single `tofu apply` whenever you need it again.

## 🧠 Knowledge check

1. OpenTofu operates on two core principles: idempotency and declarative configuration. Explain what idempotency means
    in the context of Infrastructure as Code, and why it is important for managing cloud resources.

    ??? success "Solution"

        **Idempotency** means that applying the same configuration multiple times will always result in the same
        infrastructure state. For example, if you define a compute instance in your configuration and apply it,
        running `tofu apply` again will not create a duplicate instance but will ensure that the existing instance
        matches the defined configuration.

        This is important because it prevents accidental creation of duplicate resources, makes changes predictable and
        safe, and is essential for automation and CI/CD pipelines where the same configuration may be applied many
        times.

2. After running `tofu apply`, OpenTofu creates a state file. What information does this file contain, and why is it
    important to keep it secure? What command would you use to list all resources currently tracked in the state?

    ??? success "Solution"

        The **state file** contains a mapping from the resources in your configuration to the real cloud resources
        (their IDs), the current values of all their attributes, and metadata about dependencies between resources.
        It can contain sensitive values (such as generated passwords), so it should be protected, e.g. with access
        control on the bucket and state encryption. It is also the source of truth for what OpenTofu manages, so
        losing or corrupting it can lead to orphaned resources or duplicates. To list all tracked resources:

        ```bash
        tofu state list
        ```

3. In this module you created separate service accounts for Vertex AI training, Cloud Build and Cloud Run. Why is it
    better to have separate service accounts instead of one for everything?

    ??? success "Solution"

        - **Least privilege**: each runtime identity only gets the permissions its workload needs. The training job
            can read and write the data bucket and write logs, while the web application can only read objects.
        - **Blast radius**: if the credentials of one workload leak, or its code is compromised, the damage is limited
            to what that one service account is allowed to do. A single shared account would give the attacker the
            permissions of all workloads.
        - **Auditability**: audit logs show which identity performed an action, which is only useful if the identities
            map to distinct workloads.

4. You used both `google_project_iam_member` and `google_storage_bucket_iam_member`. What is the difference, and when
    should you prefer one over the other? And what is the danger of `google_storage_bucket_iam_binding`?

    ??? success "Solution"

        `google_storage_bucket_iam_member` grants a role on a single resource (one bucket), whereas
        `google_project_iam_member` grants it on everything in the project. Prefer the narrowest scope that works
        (resource level), and use project level only for permissions that are not tied to one resource, like writing
        logs. The `_iam_member` resources are additive. The `_iam_binding` resource is authoritative for a role: it
        removes any members of that role that are not listed in your configuration, which can silently remove access
        that others (or Google's own services) rely on.

5. In this module we used `depends_on` only for enabling the Artifact Registry API, even though many resources depend on
    each other. Why are the other dependencies not declared, and why is the API different? How can you inspect the
    dependencies OpenTofu has found?

    ??? success "Solution"

        When a resource *references* an attribute of another resource (e.g.
        `google_service_account.vertex_training_sa.email`), OpenTofu creates an **implicit dependency** and orders
        creation and destruction accordingly. Adding `depends_on` to such a resource is redundant. The API
        enablement is different because the repository does not reference the `google_project_service` resource, so
        there is nothing for OpenTofu to find. In this case you need an **explicit dependency** with `depends_on`.
        You can inspect the dependencies with `tofu graph`.

6. A colleague created a bucket by hand in the console last week and it now contains data. How do you bring it under
    infrastructure as code without recreating it? What if someone later changes a setting of the bucket in the console?

    ??? success "Solution"

        Write an `import` block with the resource address and the bucket name and let OpenTofu generate the
        configuration with `tofu plan -generate-config-out=generated.tf`. After cleaning up the configuration,
        `tofu apply` adds the existing bucket to the state without changing it. If someone later changes the bucket by
        hand, the next `tofu plan` shows the **drift**. You can then either revert it with `tofu apply`, or accept it
        with `tofu apply -refresh-only` and update your configuration to match.

## Further exploration

You have now provisioned storage, compute, a container registry and the identities around them reproducibly with
OpenTofu, and learned to inspect, protect, share and check that infrastructure. That is the foundation for managing
the cloud side of an MLOps project. If you want to continue, here are some directions:

- Reuse configuration with **modules** and create several similar resources with `for_each`. See
    the [documentation on modules](https://opentofu.org/docs/language/modules/).
- Separate **environments** (e.g. dev and prod) with separate directories or
    [workspaces](https://opentofu.org/docs/language/state/workspaces/).
- Manage secrets with Secret Manager through IaC, and combine it with the secrets from
    [M21](using_the_cloud.md#secrets-management). Remember that values you put in a configuration end up in the state.
- Read Google's
    [best practices for Terraform](https://docs.cloud.google.com/docs/terraform/best-practices/general-style-structure)
    on style and structure.
- There are also other IaC tools, such as Pulumi (infrastructure in general-purpose languages like Python) and
    Crossplane (infrastructure managed from Kubernetes).
