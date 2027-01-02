![Logo](../figures/icons/engine.png){ align=right width="130"}
![Logo](../figures/icons/bucket.png){ align=right width="130"}

# Using the cloud

---

!!! info "Core Module"

!!! warning "Interface changes"

    The Google Cloud Platform (GCP) interface is constantly changing. Therefore, some of the screenshots and
    instructions in this module may be slightly outdated. However, the overall concepts and steps should still be
    applicable. If you are ever in doubt about how to do something in GCP, I recommend checking out the official
    [GCP documentation](https://cloud.google.com/docs).

In this set of exercises, we are going to get more familiar with using some of the resources that GCP offers.

## Compute

The most basic service of any cloud provider is the ability to create and run virtual machines.
In GCP this service is called [Compute Engine API](https://cloud.google.com/compute/docs/reference/rest/v1).
A virtual machine allows you to essentially run an operating system that behaves like a completely separate computer.
There are many reasons for using virtual machines:

* Virtual machines allow you to scale your operations, essentially giving you access to infinitely many individual
    computers.

* Virtual machines allow you to use large-scale hardware. For example, if you are developing a deep learning model on
    your laptop and want to know the inference time for a specific hardware configuration, you can just create a virtual
    machine with those specs and run your model.

* Virtual machines allow you to run processes in the "background". If you want to train a model for a week or more, you
    do not want to do this on your laptop as you cannot move it or do anything with it while it is training.
    Virtual machines allow you to just launch a job and forget about it (at least until you run out of credit).

<figure markdown>
![Image](figures/using_the_cloud_compute_engine.png){ width="800"  }
</figure>

### ❔ Exercises

We are now going to start using the cloud.

1. In the Google Cloud console, open the navigation menu and go to `Compute Engine → VM instances` (you can also just
    search for `Compute Engine` in the search bar). Wait for the Compute Engine API to be enabled if you are using it
    for the first time.

2. Click the `Create instance` button. You will see the following image below.

    <figure markdown>
    ![Image](figures/using_the_cloud_create_instance.png){ width="800"  }
    </figure>

    Give the virtual machine a meaningful name, and set the location to some location that is closer to where you are
    (to reduce latency, we recommend `europe-west1`). Finally, try to adjust the configuration a bit. Can you find
    at least two settings that alter the price of the virtual machine?

    ??? success "Solution"

        In general, the price of a virtual machine is determined by the class of hardware attached to it. Higher class
        CPUs and GPUs mean higher prices. Additionally, the amount of memory and disk space also affects the price.
        Finally, the location of the virtual machine also affects the price.

3. After figuring this out, create a `e2-medium` instance (leave the rest configured as default). Before clicking the
    `Create` button make sure to check the `Equivalent code` button. You should see a very long command that you
    could have typed in the terminal that would create a VM similar to configuring it through the UI.

4. After creating the virtual machine, in a local terminal type:

    ```bash
    gcloud compute instances list
    ```

    You should hopefully see the instance you have just created.

5. You can start a terminal directly by typing:

    ```bash
    gcloud compute ssh --zone <zone> <name> --project <project-id>
    ```

    You can always see the exact command that you need to run to `ssh` into a VM by selecting the
    `View gcloud command` option in the Compute Engine overview (see image below).

    <figure markdown>
    ![Image](figures/using_the_cloud_ssh_command.png){ width="800"  }
    </figure>

6. While logged into the instance, check if Python and PyTorch are installed.
    You should see that neither is installed. The VM we have only specified what
    compute resources it should have, and not what software should be in it. We
    can fix this by starting VMs based on a pre-built *virtual machine image* that already contains the software we
    need.

    1. GCP provides several ready-to-go [Deep Learning VM images](https://cloud.google.com/deep-learning-vm/docs/images)
        that come with NVIDIA drivers, CUDA, Python and PyTorch pre-installed. The images are grouped into
        *image families*, and creating a VM from a family always gives you the newest image in that family. Try running
        this command:

        ```bash
        gcloud compute images list \
            --project=deeplearning-platform-release \
            --no-standard-images \
            --format="value(family)" | sort -u
        ```

        What does the output show? Which image families contain PyTorch?

        ??? success "Solution"

            The output is a list of image families that are maintained by Google. The names describe the software
            stack in each image, for example `pytorch-2-9-cu129-ubuntu-2204-nvidia-580` contains PyTorch 2.9, CUDA
            12.9 and NVIDIA driver 580 installed on Ubuntu 22.04. Families starting with `pytorch-` contain PyTorch,
            whereas families starting with `common-` only contain the drivers and CUDA. Google regularly releases new
            families and deprecates old ones, which is why you should always check this list instead of copying a family
            name from a guide. All current images are GPU-enabled images; the older CPU-only images (and families such
            as `pytorch-latest-cpu` and `pytorch-latest-gpu`) have been deprecated and can no longer be used.

    2. Next, start (in the terminal) a new instance using one of the PyTorch image families. The command for doing it
        should look something like this:

        ```bash
        gcloud compute instances create <instance_name> \
            --zone=<zone> \
            --machine-type=<machine-type> \
            --image-family=<image-family> \
            --image-project=deeplearning-platform-release \
            --boot-disk-size=<disk-size> \
            --accelerator="type=<gpu-type>,count=1" \
            --maintenance-policy=TERMINATE \
            --metadata="install-nvidia-driver=True"
        ```

        The last three arguments attach a GPU to the VM, tell GCP that the VM should be stopped (instead of live
        migrated) during host maintenance, which is required for VMs with GPUs, and make sure the NVIDIA driver is
        installed on the first boot. You can find more info in the
        [Deep Learning VM guide](https://cloud.google.com/deep-learning-vm/docs/create-vm-instance-gcloud).

        ??? success "Solution"

            The command should look something like this:

            === "GPU"

                ```bash
                gcloud compute instances create my-instance \
                    --zone=europe-west1-b \
                    --machine-type=n1-standard-4 \
                    --image-family=pytorch-2-9-cu129-ubuntu-2204-nvidia-580 \
                    --image-project=deeplearning-platform-release \
                    --boot-disk-size=100GB \
                    --accelerator="type=nvidia-tesla-t4,count=1" \
                    --maintenance-policy=TERMINATE \
                    --metadata="install-nvidia-driver=True"
                ```

            === "No GPU quota"

                If you do not have GPU quota, you can still start a VM from the same GPU-enabled image by leaving out
                the accelerator arguments. PyTorch is still installed, it will just run on the CPU:

                ```bash
                gcloud compute instances create my-instance \
                    --zone=europe-west1-b \
                    --machine-type=e2-standard-4 \
                    --image-family=pytorch-2-9-cu129-ubuntu-2204-nvidia-580 \
                    --image-project=deeplearning-platform-release \
                    --boot-disk-size=100GB
                ```

            Remember to replace the image family with one from the list you got in the previous exercise if
            `pytorch-2-9-cu129-ubuntu-2204-nvidia-580` is no longer available. The deep learning images are large, so
            the boot disk needs to be at least 50GB.

        ??? tip "GPU notes (resource availability and drivers)"

            GPU quotas and availability vary by region/zone, so you may need to try multiple combinations. You can
            check GPU availability per region/zone in the
            [GCP GPU regions/zones guide](https://docs.cloud.google.com/compute/docs/regions-zones/gpu-regions-zones)
            or by running:

            ```bash
            gcloud compute accelerator-types list --filter="zone:europe-west1-b"
            ```

            The driver is installed on the first boot, so it can take around 5 minutes before you can `ssh` into the
            VM. If `--metadata="install-nvidia-driver=True"` does not install a working driver, install it manually
            after the VM boots:

            ```bash
            sudo apt-get update
            sudo apt-get install -y build-essential dkms linux-headers-$(uname -r)
            sudo apt-get install -y ubuntu-drivers-common
            sudo ubuntu-drivers devices
            sudo ubuntu-drivers install
            sudo reboot
            ```

            Then verify:

            ```bash
            nvidia-smi
            python3 -c "import torch; \
            print('torch:', torch.__version__); \
            print('torch.version.cuda:', torch.version.cuda); \
            print('cuda available:', torch.cuda.is_available())"
            ```

            A combination that works with a V100 GPU (check the image family list first, as described above):

            ```bash
            gcloud compute instances create "<instance_name>" \
                --zone="europe-west4-a" \
                --machine-type=n1-standard-8 \
                --image-family=pytorch-2-9-cu129-ubuntu-2204-nvidia-580 \
                --image-project=deeplearning-platform-release \
                --maintenance-policy=TERMINATE \
                --accelerator=type=nvidia-tesla-v100,count=1 \
                --metadata=install-nvidia-driver=True \
                --boot-disk-size=200GB
            ```

            Note: older GPUs like P100 can report "cuda capability too old" with recent PyTorch. If GPU setup is
            blocked by quotas or availability, continue the exercises on a VM without a GPU.

    3. `ssh` into the VM as in one of the previous exercises. Confirm that the VM indeed contains both a Python
        installation and PyTorch. Hint: you also have the possibility through the web page to start a browser
        session directly to the VMs you create:

        <figure markdown>
        ![Image](figures/using_the_cloud_vm_browser.png){ width="800" }
        </figure>

7. Everything that you have done locally can also be achieved through the web terminal, which of course comes
    pre-installed with the `gcloud` command etc.

    <figure markdown>
    ![Image](figures/using_the_cloud_terminal.png){ width="800"  }
    </figure>

    Try launching this and run some of the commands from the previous exercises.

8. Finally, we want to make sure that we do not forget to stop our VMs. VMs are charged by the minute, so even if you
    are not using them you are still paying for them. Therefore, you must remember to stop your VMs when you are not
    using them. You can do this by either clicking the `Stop` button on the VM overview page or by running the following
    command:

    ```bash
    gcloud compute instances stop <instance-name>
    ```

## Data storage

Another big part of cloud computing is the storage of data. There are many reasons that you want to store your
data in the cloud including:

* Easily being able to share
* Easily expand as you need more
* Data is stored in multiple locations, making sure that it is not lost in case of an emergency

Cloud storage is luckily also very cheap. Google Cloud only takes around $0.026 per GB per month. This means that
around 1 TB of data would cost you $26 which is more than what the same amount of data would cost on a service like
Google Drive, but the storage in Google Cloud is much more focused on enterprise usage such that you can access the data
through code.

### ❔ Exercises

When we did the exercises on [data version control](../s2_organisation_and_version_control/dvc.md), we made `dvc` store
our data in a folder on our own laptop. A big limitation of this is that nothing else can get to the data: not the
people you work with, not GitHub Actions and not the machines we use in the cloud. In these exercises we therefore move
the data from the folder to a bucket that all of them can reach.

We are going to follow the instructions from this
[page](https://dvc.org/doc/user-guide/data-management/remote-storage/google-cloud-storage)

1. Let's start by creating data storage. In the Google Cloud console, open the navigation menu and click on
    `Cloud Storage` (or search for it in the search bar). On the next page click `Create bucket`:

    <figure markdown>
    ![Image](figures/using_the_cloud_create_bucket.png){ width="800" }
    </figure>

    Give the bucket a unique name and set the location to a region close by. Finally, click `Create`.

2. After creating the bucket, enable *Object versioning* on it: click on the bucket name, select the `Protection`
    tab and set `Object versioning` to enabled. You should now be able to see the bucket online and you should be
    able to see it if you type in your local terminal:

    ```bash
    gcloud storage ls
    ```

    [`gcloud storage`](https://cloud.google.com/storage/docs/discover-object-storage-gcloud) is the recommended command
    line tool for interacting with cloud storage and allows you to create, upload, download, list, move, rename and
    delete objects in cloud storage. For example, you can upload a file to cloud storage by running:

    ```bash
    gcloud storage cp <file> gs://<bucket-name>
    ```

    Do note that many older guides use the [`gsutil`](https://cloud.google.com/storage/docs/gsutil) tool, but this is
    considered legacy and is no longer the recommended CLI.

    !!! warning "Don't let the bucket delete your old data"

        When you turn on object versioning, the console offers to `Add recommended lifecycle rules to manage version
        costs`. Leave that box unticked. Those rules delete old versions of your files automatically, and `dvc` needs
        them to go back to an earlier version of your data. If you have already added the rules, this removes them:

        ```bash
        gcloud storage buckets update gs://<bucket-name> --clear-lifecycle
        ```

3. Next, we need the Google storage extension for `dvc`.

    ```bash
    uv add dvc-gs
    ```

    This changes `pyproject.toml` and `uv.lock`. Commit both, because everyone who pulls the data needs the extension.

4. Now in your Rock-Paper-Scissors repository where you have already configured `dvc`, we are going to change the
    storage from the folder on our laptop to our newly created Google Cloud storage. The `-d` flag makes the bucket the
    new default. The old remote called `storage` stays in the configuration.

    ```bash
    uv run dvc remote add -d remote_storage gs://<bucket-name>
    ```

    In addition, we are also going to modify the remote to support object versioning (called `version_aware` in `dvc`):

    ```bash
    uv run dvc remote modify remote_storage version_aware true
    ```

    The box below explains what this does, and why you want it.

    !!! info "What does `version_aware` do?"

        By default, `dvc` stores your data as
        [content-addressable storage](https://dvc.org/doc/user-guide/project-structure/internal-files#structure-of-the-cache-directory),
        like in the `dvc_storage` folder: every file is named after a hash of its content, and only `dvc` can tell which
        file is which. With `version_aware`, the files in the bucket have the same names and folders as on your laptop,
        and the bucket's own object versioning keeps the old versions:

        ```txt
        default:        gs://<bucket-name>/files/md5/5b/bf5a52328e7439ae6e719dfe712200
        version_aware:  gs://<bucket-name>/data/processed/train_images.pt
        ```

        The advantage is that you can also get the data without `dvc`. A training job in the cloud then needs neither
        `dvc` nor your git repository, only access to the bucket:

        ```bash
        gcloud storage cp -r gs://<bucket-name>/data/processed .
        ```

        Later in this module, you will see that Vertex AI can even read the files directly, as if the bucket was a local
        folder.

        Two things to be aware of:

        * Without `dvc`, you get the newest version of every file, whatever version of your code you have checked out.
            Files that you have deleted from your data are also still there. Use `dvc pull` when you need exactly the
            version that belongs to a commit.
        * It is slow when you have many small files, because `dvc` looks up the version of each file, one at a time. If
            you only use the data through `dvc`, you are better off without it.

5. The above command will change the `.dvc/config` file. `git add` and `git commit` the changes to that file.
    Finally, push data to the cloud.

    ```bash
    uv run dvc push --no-run-cache  # (1)!
    ```

    1. :man_raising_hand: The `--no-run-cache` flag is used to avoid pushing the cache file to the cloud, which is
        not supported by the Google Cloud storage.

    This first push takes a while. For the Rock-Paper-Scissors dataset, with around 2,900 files, it took us
    13 minutes, and most of that is after the upload itself, when `dvc` looks up which version each file got in the
    bucket. Let it run in its own terminal and continue reading. Later pushes also check every file, which took us about
    6 minutes for a small change.

6. Run `git status` after the push. Which file has changed, and why?

    ??? success "Solution"

        `data.dvc` has changed. With `version_aware`, `dvc push` writes the version that every file got in the bucket
        into `data.dvc`, which you can see with `git diff data.dvc`. This is how `dvc` finds the right version of a file
        later, because the files in the bucket have the same names as on your laptop and not a hash. The `data.dvc` that
        you committed before the push does not have this information, so someone who clones your repository cannot pull
        the data from the bucket yet.

    Commit the file again and push it to GitHub:

    ```bash
    git add data.dvc
    git commit -m "Move data to the bucket"
    git push
    ```

    From now on, the order when your data changes is `dvc add`, `dvc push`, `git add data.dvc`, `git commit` and
    `git push`.

7. Finally, make sure that you can pull the data from the bucket. The easiest way to see this is to act as someone new
    on the project: clone your repository from GitHub into another folder, and pull the data there.

    ```bash
    cd ..
    git clone <my-git-repo> bucket-test
    cd bucket-test
    uv sync
    uv run dvc pull --no-run-cache data/processed
    ```

    Check that the four files in `data/processed` are there, and delete the `bucket-test` folder afterward. We only pull
    the processed data because that takes seconds. A `dvc pull` of everything took us 20 minutes, again because of the
    many small images. Only pulling what you need is a good habit in general.

8. The tags `v1.0` and `v2.0` are from before the bucket existed. Where does `dvc pull` get the data from if you go back
    to one of them, and what does that mean for the people you work with?

    ??? success "Solution"

        From the folder on your laptop. The `.dvc/config` file is part of the git history, so with `v1.0` checked out
        the default remote is still `storage`. That works on your laptop as long as you keep the `dvc_storage` folder,
        but nobody else can get that data. Only the versions that you push to the bucket from now on are available for
        everyone. In a real project you would therefore set up shared storage before you make the first version.

This setup should work when trying to access the data from your laptop, which we authenticated in the previous
module. However, how can you access the data from a virtual machine, inside a docker container or from a different
laptop? We in general recommend two ways:

* You can make the bucket publicly accessible, i.e. no authentication is needed. That means that anyone with the URL
    to the data can access it. This is the easiest way to do it, but also the least secure. You can read more about
    how to make your buckets public [in the making data public guide](https://cloud.google.com/storage/docs/access-control/making-data-public).

* You can use the service account that you created in the previous module to authenticate the VM. This is the most
    secure way to do it, but also the most complicated. You first need to give the service account the correct
    permissions. Then you need to authenticate using the service account. In `dvc` this is done by setting the
    environment variable `GOOGLE_APPLICATION_CREDENTIALS` to the path of

    === "Linux/MacOS"

        ```bash
        export GOOGLE_APPLICATION_CREDENTIALS="/path/to/your/credentials.json"
        ```

    === "Windows (PowerShell)"

        ```bash
        $env:GOOGLE_APPLICATION_CREDENTIALS="C:\path\to\your\credentials.json"
        ```

## Artifact registry

You should hopefully at this point have seen the strength of using containers to create reproducible environments. They
allow us to specify exactly the software that we want to run inside our VMs. However, you should already have run into
two problems with containers

* The building process can take a lot of time
* Docker images can be large

For this reason, we want to move both the building process and the storage of images to the cloud. In GCP the two
services that we are going to use for this are called [Cloud Build](https://cloud.google.com/build) for building the
containers in the cloud and [Artifact registry](https://cloud.google.com/artifact-registry) for storing the images
afterward.

### ❔ Exercises

In these exercises, I recommend that you start with a dummy version of some code to make sure that the building process
does not take too long. Below is a simple Python script that does image classification using Sklearn, together with
the corresponding `pyproject.toml` file and `Dockerfile`.

??? example "Python script"

    ```python linenums="1" title="main.py"
    --8<-- "s6_the_cloud/exercise_files/main.py"
    ```

??? example "pyproject.toml"

    ```toml linenums="1" title="pyproject.toml"
    --8<-- "s6_the_cloud/exercise_files/pyproject.toml"
    ```

??? example "Dockerfile"

    ```dockerfile linenums="1" title="Dockerfile"
    --8<-- "s6_the_cloud/exercise_files/Dockerfile"
    ```

The docker images for this application are therefore going to be substantially faster to build and smaller in size than
the images we are used to that use PyTorch.

1. Start by enabling the services `Google Artifact Registry API` and `Google Cloud Build API`. This can be
    done through the website (by searching for the services) or can also be enabled from the terminal:

    ```bash
    gcloud services enable artifactregistry.googleapis.com
    gcloud services enable cloudbuild.googleapis.com
    ```

2. The first step is creating an artifact repository in the cloud. You can either do this through the UI or by using
    `gcloud` in the command line.

    === "UI"

        Find the `Artifact Registry` service (search for it in the search bar) and click on it. From there click on the
        `Create repository` button. You should see the following page:

        <figure markdown>
        ![Image](figures/using_the_cloud_artifact_registry.png){ width="800" }
        </figure>

        Give the repository a name, make sure to set the format to `Docker` and specify the region. At the bottom of the
        page you can optionally add cleanup policies. We recommend that you add them to keep costs down. Note that a
        *keep* policy only protects images from deletion, so you need two policies: a *delete* policy that matches all
        images (e.g. tag state `Any`) and a *keep* policy with the `Keep most recent versions` option and a keep count
        of `5`. Click `Create` and you
        should now see the repository in the list of repositories.

    === "Command line"

        ```bash
        gcloud artifacts repositories create <registry-name> \
            --repository-format=docker \
            --location=europe-west1 \
            --description="My docker registry"
        ```

        where you need to replace `<registry-name>` with a name of your choice. You can read more about the command
        [here](https://cloud.google.com/sdk/gcloud/reference/artifacts/repositories/create). We recommend that after
        creating the repository you update it with a cleanup policy to keep costs down. You can do this by running:

        ```bash
        gcloud artifacts repositories set-cleanup-policies <registry-name> \
            --project=<project-id> \
            --location=<region> \
            --policy=policy.json \
            --no-dry-run
        ```

        where the `policy.json` file should look something like this:

        ```json
        [
            {
                "name": "delete-old-images",
                "action": {"type": "Delete"},
                "condition": {"tagState": "any"}
            },
            {
                "name": "keep-minimum-versions",
                "action": {"type": "Keep"},
                "mostRecentVersions": {
                    "keepCount": 5
                }
            }
        ]
        ```

        A *keep* policy on its own deletes nothing: it only protects the matching images from the *delete* policies.
        Together, the two policies delete every image except the 5 most recent versions.
        and you can read more about the command
        [here](https://cloud.google.com/artifact-registry/docs/repositories/cleanup-policy).

    Whenever we in the future want to push or pull to this artifact repository we can refer to it using this URL:

    ```txt
    <region>-docker.pkg.dev/<project-id>/<registry-name>
    ```

    for example, `europe-west1-docker.pkg.dev/dtumlops-335110/container-registry` would be a valid URL (this is the one
    I created).

3. We are now ready to build our containers in the cloud. In principle, GCP cloud build works out of the box with docker
    files. However, the recommended way is to add specialized `cloudbuild.yaml` files. You can think of the
    `cloudbuild.yaml` file as the corresponding file in GCP as workflow files are in GitHub actions, which you learned
    about in the [GitHub Actions](../s5_continuous_integration/github_actions.md) module. It is essentially a file
    that specifies a list of steps that should be executed to do something, but the syntax is different.

    Look at the [documentation](https://cloud.google.com/artifact-registry/docs/configure-cloud-build) on how to write
    a `cloudbuild.yaml` file for building and pushing a docker image to the artifact registry. Try to implement such a
    file in your repository.

    ??? success "Solution"

        For building docker images the syntax is as follows:

        ```yaml
        steps:
        - name: 'gcr.io/cloud-builders/docker'
          id: 'Build container image'
          args: [
            'build',
            '.',
            '-t',
            'europe-west1-docker.pkg.dev/$PROJECT_ID/<registry-name>/<image-name>',
            '-f',
            '<path-to-dockerfile>'
          ]
        - name: 'gcr.io/cloud-builders/docker'
          id: 'Push container image'
          args: [
            'push',
            'europe-west1-docker.pkg.dev/$PROJECT_ID/<registry-name>/<image-name>'
          ]
        options:
          logging: CLOUD_LOGGING_ONLY
        ```

        where you need to replace `<registry-name>`, `<image-name>` and `<path-to-dockerfile>` with your own values.
        You can hopefully recognize the syntax from the docker exercises. In this example, we are calling the
        `cloud-builders/docker` service with both the `build` and `push` arguments.

4. You can now try to trigger the `cloudbuild.yaml` file from your local machine. What `gcloud` command would you use
    to do this?

    ??? success "Solution"

        You can trigger a build by running the following command:

        ```bash
        gcloud builds submit . --config=cloudbuild.yaml
        ```

        This command will submit a build to the cloud build service using the configuration file `cloudbuild.yaml` in
        the current directory. The `.` specifies that the build context is the current directory. The build context is
        all the files that are uploaded to the cloud build service, thus if your Dockerfile has `COPY` commands that
        copy files from the local directory to the container, these files need to be in the build context. Do note that
        by default all files in your `.gitignore` file are excluded from the build context, but you can override this
        by using the `--ignore-file` flag, which you can read more about
        [here](https://cloud.google.com/sdk/gcloud/reference/builds/submit).

5. Instead of relying on manually submitting builds, we can set up the build process as continuous integration such
    that it is triggered every time we push code to the repository. This is done by setting up a
    [trigger](https://cloud.google.com/build/docs/triggers) in the GCP console. Navigate to the `Cloud Build → Triggers`
    page:

    <figure markdown>
    ![Image](figures/using_the_cloud_triggers.png){ width="800"  }
    </figure>

    Click the `Connect Repository` button.

    1. Go through the steps of selecting a region, authenticating your GitHub profile with GCP and choosing the
        repository that you want to set up build triggers for. For now, skip the `Create a trigger (optional)` part by
        pressing `Done` at the end.

        <figure markdown>
        ![Image](figures/using_the_cloud_connect_repository.png){ width="800"  }
        </figure>

    2. Navigate back to the `Triggers` homepage and click `Create trigger`. Set the following:

        * Give a name
        * Region: choose the region that builds should run in, e.g. `europe-west1`
        * Event: choose `Push to a branch`
        * Source: choose `2nd generation` and the repository you just connected
        * Branch: choose `^main$`
        * Configuration: choose `Cloud Build configuration file (yaml or json)` and point it to your `cloudbuild.yaml`

        Finally, click the `Create` button and the trigger should show up on the triggers page.

    3. To activate the trigger, push some code to the chosen repository.

    4. Go to the `Cloud Build` page and you should see the image being built and pushed.

        <figure markdown>
        ![Image](figures/using_the_cloud_build_history.png){ width="800"  }
        </figure>

        Try clicking on the build to check out the build process and build summary. As you can see from the image, if a
        build is failing you will often find valuable info by looking at the build summary. If your build is failing try
        to configure it to run in a specific region, e.g. `europe-west1`. You can find the full list of supported
        regions in the [documentation](https://cloud.google.com/build/docs/locations).

    5. If/when your build is successful, navigate to the `Artifact Registry` page. You should hopefully find that the
        image you just built was pushed here. Congrats!

6. Make sure that you can pull your image down to your laptop

    ```bash
    docker pull <region>-docker.pkg.dev/<project-id>/<registry-name>/<image-name>:<image-tag>
    ```

    you will need to authenticate `docker` with GCP first. Instructions can be found
    [in the docker auth guide](https://cloud.google.com/artifact-registry/docs/docker/authentication#gcloud-helper), but
    the following command should hopefully be enough to make `docker` and GCP talk to each other:

    ```bash
    gcloud auth configure-docker <region>-docker.pkg.dev
    ```

    where you need to replace `<region>` with the region you are using. Do note you need to have `docker` actively
    running in the background, just like any other time you want to use `docker`.

7. Automatization through the cloud is in general the way to go, but sometimes you may want to manually create images
    and push them to the registry. Figure out how to push an image to your `Artifact Registry`. For simplicity, you can
    just push the `busybox` image you downloaded during the initial docker exercises. This
    [page](https://cloud.google.com/artifact-registry/docs/docker/pushing-and-pulling) should help you with the exercise.

    ??? success "Solution"

        Pushing to a repository is similar to pulling. Assuming that you have already built an image called `busybox`
        you can push it to the repository by running:

        ```bash
        docker tag busybox <region>-docker.pkg.dev/<project-id>/<registry-name>/busybox:latest
        docker push <region>-docker.pkg.dev/<project-id>/<registry-name>/busybox:latest
        ```

        where you need to replace `<region>`, `<project-id>` and `<registry-name>` with your own values.

8. (Optional) Instead of using the built-in trigger in GCP, another way to activate the build-on code changes is to
    integrate with GitHub Actions. This has the benefit that we can make the build process depend on other steps in the
    pipeline. For example, in the image below we have conditioned the build to only run if tests are passing on
    all operating systems. Let's try to implement this.

    <figure markdown>
    ![Image](figures/using_the_cloud_job_dependency.png){ width="800"  }
    </figure>

    1. Start by adding a new secret to GitHub with the name `GCLOUD_SERVICE_KEY` and the value of the service account
        key that you created in the previous module. This is needed to authenticate the GitHub action with GCP.

    2. We assume that you already have a workflow file that runs some unit tests:

        ```yaml
        name: Unit tests & build

        on:
          push:
            branches: [main]
          pull_request:
            branches: [main]

        jobs:
          test:
        ```

        We now want to add a job that triggers the build process in GCP. How can you make the `build` job depend on
        the `test` job? Hint: Relevant
        [documentation](https://docs.github.com/en/actions/using-jobs/using-jobs-in-a-workflow).

        ??? success "Solution"

            You can make the `build` job depend on the `test` job by adding the `needs` keyword to the `build` job:

            ```yaml
            name: Unit tests & build

            on:
              push:
                branches: [main]
              pull_request:
                branches: [main]

            jobs:
              test:
                ...
              build:
                needs: test
                ...
            ```

    3. Additionally, we probably only want to build the image if the job is running on our main branch, i.e. not part
        of a pull request. How can you make the `build` job only run on the main branch?

        ??? success "Solution"

            ```yaml
            name: Unit tests & build

            on:
              push:
                branches: [main]
              pull_request:
                branches: [main]

            jobs:
              test:
                ...
              build:
                needs: test
                if: ${{ github.event_name == 'push' && github.ref == 'refs/heads/main' }}
                ...
            ```

    4. Finally, we need to add the steps to submit the build job to GCP. You need four steps:

        * Check out the code
        * Authenticate with GCP
        * Set up gcloud
        * Submit the build

        How can you do this? Hint: For the first two steps these two GitHub actions can be useful:
        [auth](https://github.com/google-github-actions/auth) and
        [setup-gcloud](https://github.com/google-github-actions/setup-gcloud).

        ??? success "Solution"

            ```yaml
            name: Unit tests & build

            on:
              push:
                branches: [main]
              pull_request:
                branches: [main]

            jobs:
              test:
                ...
              build:
                needs: test
                if: ${{ github.event_name == 'push' && github.ref == 'refs/heads/main' }}
                runs-on: ubuntu-latest
                steps:
                - name: Checkout code
                  uses: actions/checkout@v7

                - name: Auth with GCP
                  uses: google-github-actions/auth@v3
                  with:
                    credentials_json: ${{ secrets.GCLOUD_SERVICE_KEY }}

                - name: Set up Cloud SDK
                  uses: google-github-actions/setup-gcloud@v3

                - name: Submit build
                  run: gcloud builds submit . --config=cloudbuild.yaml
            ```

9. (Optional) The `cloudbuild` specification format allows you to specify so-called
    [substitutions](https://cloud.google.com/build/docs/configuring-builds/substitute-variable-values). A substitution
    is simply a way to replace a variable in the `cloudbuild.yaml` file with a value that is known only at runtime. This
    can be useful for using the same `cloudbuild.yaml` file for multiple builds. Try to implement a substitution in your
    docker cloud build file such that the image name is a variable.

    !!! note "Build in substitutions"

        You have probably already encountered substitutions like `$PROJECT_ID` in the `cloudbuild.yaml` file. These are
        substitutions that are automatically replaced by GCP. Other commonly used are `$BUILD_ID`, `$PROJECT_NUMBER`
        and `$LOCATION`. You can find a full list of built-in substitutions
        [here](https://cloud.google.com/build/docs/configuring-builds/substitute-variable-values#using_default_substitutions).

    ??? success "Solution"

        We just need to add the `substitutions` field to the `cloudbuild.yaml` file. For example, if we want to replace
        the image name with a variable called `_IMAGE_NAME` we can do the following:

        ```yaml
        steps:
        - name: 'gcr.io/cloud-builders/docker'
          id: 'Build container image'
          args: [
            'build',
            '.',
            '-t',
            'europe-west1-docker.pkg.dev/$PROJECT_ID/<registry-name>/$_IMAGE_NAME',
            '-f',
            '<path-to-dockerfile>'
          ]
        - name: 'gcr.io/cloud-builders/docker'
          id: 'Push container image'
          args: [
            'push',
            'europe-west1-docker.pkg.dev/$PROJECT_ID/<registry-name>/$_IMAGE_NAME'
          ]
        options:
          logging: CLOUD_LOGGING_ONLY
        substitutions:
          _IMAGE_NAME: 'my_image'
        ```

        Do note that user substitutions are prefixed with an underscore `_` to distinguish them from built-in ones.
        You can read more
        [here](https://cloud.google.com/build/docs/configuring-builds/substitute-variable-values#using_user-defined_substitutions).

    1. How would you provide the value for the `_IMAGE_NAME` variable to the `gcloud builds submit` command?

        ??? success "Solution"

            You can provide the value for the `_IMAGE_NAME` variable by adding the `--substitutions` flag to the
            `gcloud builds submit` command:

            ```bash
            gcloud builds submit . --config=cloudbuild.yaml --substitutions=_IMAGE_NAME=my_image
            ```

            If you want to provide more than one substitution you can do so by separating them with a comma.

## Training

As the final step in our journey through different GCP services in this module, we are going to look at the training of
our models. This is one of the important tasks that GCP can help us with because we can always rent more hardware as
long as we have credits, meaning that we can both scale horizontally (run more experiments) and vertically (run longer
experiments).

We are going to check out two ways of running our experiments. First, we are going to return to the Compute Engine
service because it gives the most simple form of scaling of experiments. That is: we create a VM with an appropriate
docker image, start it, log into the VM and run our experiments. Most people can run a couple of experiments in parallel
this way. However, what if there was an abstract layer that automatically created a VM for us, launched our experiments
and then closed the VM afterwards?

This is where the [Vertex AI](https://cloud.google.com/vertex-ai/docs) service comes into play. This is a dedicated service
for handling ML models in GCP in the cloud. Vertex AI is in principle an end-to-end service that can take care of
everything machine learning-related in the cloud. In this course, we are primarily focused on just the training of our
models, and then use other services for other parts of our pipeline.

!!! note "Vertex AI or Gemini platform?"

    Google has renamed this service more than once. In parts of the cloud console and the documentation it is now
    called *Gemini platform (formerly Vertex AI)*. The APIs, the `gcloud ai` commands and the `aiplatform` service
    names are the same, so everything in this module works no matter which name you see.

### ❔ Exercises

1. Let's start by going through how we could train a model using PyTorch using the Compute Engine service:

    1. Start by creating an appropriate VM. All current Deep Learning VM images are GPU-enabled (the older CPU-only
        image families have been deprecated), but PyTorch still runs on the CPU if you do not attach an accelerator:

        ```bash
        gcloud compute instances create <instance-name> \
            --zone europe-west1-b \
            --image-family=pytorch-2-9-cu129-ubuntu-2204-nvidia-580 \
            --image-project=deeplearning-platform-release
        ```

        Alternatively, if you have access to a GPU in your GCP account you could start a VM in the following way:

        ```bash
        gcloud compute instances create <instance-name> \
            --zone europe-west4-a \
            --image-family=pytorch-2-9-cu129-ubuntu-2204-nvidia-580 \
            --image-project=deeplearning-platform-release \
            --accelerator="type=nvidia-tesla-t4,count=1" \
            --metadata="install-nvidia-driver=True" \
            --maintenance-policy TERMINATE
        ```

        As always, check with `gcloud compute images list --project=deeplearning-platform-release --no-standard-images`
        which image families are currently available, and pick a newer `pytorch-*` family if the one above is not.

    2. Next log into your newly created VM. You can either open an `ssh` terminal in the cloud console or run the
        following command:

        ```bash
        gcloud compute ssh <instance-name>
        ```

    3. It is recommended to always check that the VM we get is actually what we asked for. In this case, the VM should
        have PyTorch pre-installed so let's check for that by running

        ```bash
        python -c "import torch; print(torch.__version__)"
        ```

        Additionally, if you have a VM with GPU support also try running the `nvidia-smi` command.

    4. When you have logged in to the VM, it works as your machine. Therefore to run some training code you would
        need to do the same setup step you have done on your machine: clone your GitHub, install dependencies,
        download data, and run code. Try doing this to make sure you can train a model.

2. The above exercises should hopefully have convinced you that it can be hard to scale experiments using the Compute
    Engine service. The reason is that you need to manually start, set up and stop a separate VM for each experiment.
    Instead, let's try to use the Vertex AI service to train our models.

    1. Start by enabling it by searching for `Vertex AI` in the cloud console by going to the service or by running the
        following command:

        ```bash
        gcloud services enable aiplatform.googleapis.com
        ```

    2. The way we are going to use Vertex AI is to create custom jobs because we have already developed docker
        containers that contain everything to run our code. Thus the only command that we need to use is the
        `gcloud ai custom-jobs create` command. An example here would be:

        ```bash
        gcloud ai custom-jobs create \
            --region=europe-west1 \
            --display-name=test-run \
            --config=config.yaml \
            --command=python,src/my_project/train.py \
            --args=--epochs=10,--batch-size=128
        ```

        The `--command` and `--args` flags (both given as comma-separated lists, so `python,src/...` becomes the two
        words `python src/...`) override the `command` and `args` fields of the `containerSpec` in the configuration
        file, so they are only needed if you want to change the defaults. Essentially, this command combines everything
        into one command: it first creates a VM with the specs specified by a configuration file, then loads a container
        specified again in the configuration file, and finally it runs everything. An example of a config file could be:

        === "CPU"

            ```yaml
            # config_cpu.yaml
            workerPoolSpecs:
                machineSpec:
                    machineType: n1-highmem-2
                replicaCount: 1
                containerSpec:
                    imageUri: <region>-docker.pkg.dev/<project-id>/<registry-name>/<image-name>:<image-tag>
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
                    imageUri: <region>-docker.pkg.dev/<project-id>/<registry-name>/<image-name>:<image-tag>
            ```

            In this case we are requesting an Nvidia Tesla T4 GPU. This will only work if you have a quota for
            allocating this type of GPU in the Vertex AI service. To check your quota, go to the
            [Quotas & System Limits](https://console.cloud.google.com/iam-admin/quotas) page under `IAM & Admin` and
            search for `custom_model_training_nvidia_t4` in the `Filter` field to see the quota. If not, you can try
            to request a quota increase. Remember that it is not enough to just request a quota for the GPU; the
            request needs to be approved by Google before you can use it.

        You can read more about the configuration formatting
        [in the CustomJobSpec reference](https://cloud.google.com/vertex-ai/docs/reference/rest/v1/CustomJobSpec)
        and the different types of machines
        [in the documentation](https://cloud.google.com/vertex-ai/docs/training/configure-compute#machine-types). Try to
        execute a job using the `gcloud ai custom-jobs create` command. For additional documentation you can look at
        [the documentation on the command](https://cloud.google.com/sdk/gcloud/reference/ai/custom-jobs/create)
        and [this page](https://cloud.google.com/vertex-ai/docs/training/create-custom-job#without-autopackaging) and
        [this page](https://cloud.google.com/vertex-ai/docs/training/configure-compute).

    3. Assuming you manage to launch a job, you should see an output like this:

        <figure markdown>
        ![Image](figures/using_the_cloud_vertex_custom.png){ width="800"  }
        </figure>

        Try executing the commands that are outputted to look at both the status and the progress of your job.

    4. In addition, you can also visit the `Custom Jobs` tab in the `training` part of Vertex AI.

        <figure markdown>
        ![Image](figures/using_the_cloud_vertex_job.png){ width="800"  }
        </figure>

        You will need to select the specific region that you submitted your job to in order to see the job.

    5. During custom training, we do not necessarily need to use `dvc` for downloading our data. A more efficient way is
        to use cloud storage as a
        [mounted file system](https://cloud.google.com/vertex-ai/docs/training/cloud-storage-file-system).
        This allows us to access data directly from the cloud storage without having to download it first. All our
        training jobs are automatically mounted to a `gcs` folder in the root directory. Try to access the data from your
        training script:

        ```python
        # loading from a bucket using mounted file system
        data = torch.load('/gcs/<my-bucket-name>/data.pt')
        # writing to a bucket using mounted file system
        torch.save(data, '/gcs/<my-bucket-name>/data.pt')
        ```

        If you pushed your data with `version_aware`, your processed data is in
        `/gcs/<my-bucket-name>/data/processed/`.

        should speed up the training process a bit.

    6. Your code may depend on environment variables for authenticating, for example with weights and biases during
        training. These can also be specified in the configuration file. How would you do this?

        ??? success "Solution"

            You can specify environment variables in the configuration file by adding the `env` field to the
            `containerSpec` field. For example, if you want to specify the `WANDB_API_KEY` you can do it like this:

            ```yaml
            workerPoolSpecs:
                machineSpec:
                    machineType: n1-highmem-2
                replicaCount: 1
                containerSpec:
                    imageUri: <region>-docker.pkg.dev/<project-id>/<registry-name>/<image-name>:<image-tag>
                    env:
                    - name: WANDB_API_KEY
                      value: <your-wandb-api-key>
            ```

            You need to replace `<your-wandb-api-key>` with your actual key. Also, remember that this file
            now contains a secret and should be treated as such.

    7. Try to execute multiple jobs with different configurations, e.g., change the `--args` field in the `gcloud ai
        custom-jobs create` command at the same time. This should hopefully show you how easy it is to scale experiments
        using the Vertex AI service.

## Secrets management

Similar to GitHub Actions, GCP also has secrets storage that can be used to keep secrets safe. This is called the
[Secret Manager](https://cloud.google.com/secret-manager/docs) in GCP. By using the Secret Manager, we have the option
of injecting secrets into our code without having to store them in the code itself.

### ❔ Exercises

1. Let's look at the example from before where we have a config file like this for custom Vertex AI jobs:

    ```yaml
    workerPoolSpecs:
        machineSpec:
            machineType: n1-highmem-2
        replicaCount: 1
        containerSpec:
            imageUri: <region>-docker.pkg.dev/<project-id>/<registry-name>/<image-name>:<image-tag>
            env:
            - name: WANDB_API_KEY
              value: $WANDB_API_KEY
    ```

    We do not want to store the `WANDB_API_KEY` in the config file, rather we would like to store it in the Secret
    Manager and inject it right before the job starts. Let's figure out how to do that.

    1. Start by enabling the secrets manager API by running the following command:

        ```bash
        gcloud services enable secretmanager.googleapis.com
        ```

    2. Next, go to the secrets manager in the cloud console and create a new secret. You just need to give it a name, a
        value and leave the rest as default. Add one or more secrets like in the image below.

        <figure markdown>
        ![Image](figures/using_the_cloud_secret_manager.png){ width="800"  }
        </figure>

    3. We are going to inject the secrets into our training job by using cloudbuild. Create a new cloudbuild file called
        `vertex_ai_train.yaml` and add the following content:

        ```yaml linenums="1" title="vertex_ai_train.yaml"
        steps:
        - name: "alpine"
          id: "Replace values in the training config"
          entrypoint: "sh"
          args:
            - '-c'
            - |
              apk add --no-cache gettext
              envsubst < config.yaml > config.yaml.tmp
              mv config.yaml.tmp config.yaml
          secretEnv: ['WANDB_API_KEY']

        - name: 'alpine'
          id: "Show config"
          waitFor: ['Replace values in the training config']
          entrypoint: "sh"
          args:
            - '-c'
            - |
              cat config.yaml

        - name: 'gcr.io/cloud-builders/gcloud'
          id: 'Train on vertex AI'
          waitFor: ['Replace values in the training config']
          args: [
            'ai',
            'custom-jobs',
            'create',
            '--region',
            'europe-west1',
            '--display-name',
            'example-mlops-job',
            '--config',
            '${_VERTEX_TRAIN_CONFIG}',
          ]
        substitutions:
          _VERTEX_TRAIN_CONFIG: 'config.yaml'
        availableSecrets:
          secretManager:
          - versionName: projects/$PROJECT_ID/secrets/WANDB_API_KEY/versions/latest
            env: 'WANDB_API_KEY'
        ```

        Slowly go through the file and try to understand what each step does.

        ??? success "Solution"

            There are two parts to using secrets in cloud build. First, there is the `availableSecrets` field that
            specifies what secrets from the Secret Manager should be injected into the build. In this case, we are
            injecting the `WANDB_API_KEY` and setting it as an environment variable. The second part is the `secretEnv`
            field in the first step. This field specifies which secrets should be available in the first step.
            The steps are then doing:

            1. The first step calls the [envsubst](https://www.baeldung.com/linux/envsubst-command) command which is a
                general Linux command that replaces environment variables in a file. In this case, it replaces the
                `$WANDB_API_KEY` with the actual value of the secret. We then save the file as `config.yaml.tmp` and
                rename it back to `config.yaml`.

            2. The second step is just to show that the replacement was successful. This is mostly for debugging
                purposes and can be removed.

            3. The third step is the actual training job. It waits for the first step to finish before running.

    4. Finally, try to trigger the build

        ```bash
        gcloud builds submit . --config=vertex_ai_train.yaml
        ```

        and check that the `WANDB_API_KEY` is correctly injected into the `config.yaml` file.

## 🧠 Knowledge check

1. In the Compute Engine, we have the option to either stop or suspend the VMs, can you describe what the difference is?

    ??? success "Solution"

        [Suspended instances](https://cloud.google.com/compute/docs/instances/suspend-resume-instance) preserve the
        guest OS memory, device state, and application state. You will not be charged for a suspended VM but will be
        charged for the storage of the aforementioned states.
        [Stopped instances](https://cloud.google.com/compute/docs/instances/stop-start-instance#stop-vm) do not
        preserve any of the states and you will be charged for the storage of the disk. However, in both cases if the
        VM instances have resources attached to them, such as static IPs and persistent disks, they are charged until
        they are deleted.

2. As seen in the exercises, a `cloudbuild.yaml` file often contains multiple steps. How would you make steps dependent
    on each other e.g. one step can only run if another step has finished? And how would you make steps execute
    concurrently?

    ??? success "Solution"

        In both cases, the solution is the `waitFor` field. If you want a step to wait for another step to finish you
        need to give the first step an `id` and then specify that `id` in the `waitFor` field of the second step.

        ```yaml
        steps:
        - name: 'alpine'
          id: 'step1'
          entrypoint: 'sh'
          args: ['-c', 'echo "Hello World"']
        - name: 'alpine'
          id: 'step2'
          entrypoint: 'sh'
          args: ['-c', 'echo "Hello World 2"']
          waitFor: ['step1']
        ```

        If you want steps to run concurrently you can set the `waitFor` field to `['-']`:

        ```yaml
        steps:
        - name: 'alpine'
          id: 'step1'
          entrypoint: 'sh'
          args: ['-c', 'echo "Hello World"']
        - name: 'alpine'
          id: 'step2'
          entrypoint: 'sh'
          args: ['-c', 'echo "Hello World 2"']
          waitFor: ['-']
        ```

This ends the session on how to use Google Cloud services for now. In a future session, we are going to investigate some
more of the services offered in GCP, in particular for deploying the models that we have just trained.
