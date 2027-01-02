![Logo](../figures/icons/labelstudio.png){ align=right width="130"}
![Logo](../figures/icons/vertex.png){ align=right width="130"}

# Closing the loop

---

!!! info "Core Module"

In [Data drifting](data_drifting.md) the drift job told you that the photos people send look nothing like the reference
data, and that the live model piles them into one class. It could not tell you how often the model is wrong: for that
you need labels. This module gets them, and takes them all the way back into production: a human labels a production
window, the labelled images become a new batch of training data, the pipeline rebuilds the training data, a
**candidate model** is trained and compared with the **live model**, and if it is better, it replaces it.

<figure markdown>
![The loop](figures/closing_the_loop_light.svg#only-light){ width="1000" }
![The loop](figures/closing_the_loop_dark.svg#only-dark){ width="1000" }
<figcaption>
The API writes every request to the production window. <code>label_batch.py</code> lands part of it in
<code>raw/</code> as a pending batch, a human labels it in Label Studio, and <code>export_labels.py</code> writes the
label snapshot. DVC records the new version of <code>raw/</code> in the file <code>raw.dvc</code>, and pushing that file
starts the workflow. The workflow rebuilds the training data, trains a candidate, compares it with the live model on the
holdout set, and promotes it if it is better.
</figcaption>
</figure>

The module has three parts. In the first you label a production window. In the second you run the rest of the loop by
hand, one command after the other, so that you see every step and every file. In the third a GitHub Actions workflow
runs the same commands when DVC records a new version of the data, and then waits for a human to approve before it
deploys.

The module takes about 3 hours. Steps that take a while say so.

## The data and the tools

The training data is kept in the same two folders as in
[Code structure](../s2_organisation_and_version_control/code_structure.md), only now in a bucket:

* `raw/` is the data exactly as it arrived: the images and their labels. It is only ever added to.
* `processed/` is what a model trains on. It holds the **image table**, with one row per labelled image, where every row
    has passed the validation, and the tensors of 64 x 64 images, split into train, validation and test.

Only `raw/` is irreplaceable. `processed/` is built from it by a **data pipeline**, so it can always be built again.
When something is wrong in `processed/`, you fix the pipeline and rerun it. Your `data.py` was a small version of this:
it turned `data/raw` into `data/processed`.

The module uses three tools that are new in the course. You don't need to know them beforehand:

* [Label Studio](https://labelstud.io/) is a web application for labelling data. It shows a person one image at a time,
    stores the answers, and exports them.
* [Prefect](https://docs.prefect.io/) runs pipelines. You mark Python functions as **tasks** with `@task`, and the
    function that calls them as a **flow** with `@flow`. Prefect then records when each task ran, what it logged and
    whether it failed.
* [pandera](https://pandera.readthedocs.io/) validates tables. You write down what a valid table looks like in a
    **schema**, for example that the column `label` only holds `paper`, `rock` or `scissors`, and pandera reports every
    row that breaks a rule.

## Labelling a production window

You keep working in the `monitoring_stack` folder from [System monitoring](monitoring.md). These are the files of this
module:

| File | What it is |
| --- | --- |
| `label_batch.py` | Lands a span of the production window in `raw/` as a new batch, and creates its Label Studio project |
| `export_labels.py` | Exports the labels and writes the label snapshot, with gaps for you to fill. `export_labels_solution.py` is the filled-in version. |
| `pipeline.py`, `data_rules.csv` | The data pipeline, which builds `processed/` from `raw/`, and its reviewed fixes |
| `pipeline.dockerfile`, `trainer.dockerfile`, `jobs.requirements.txt` | The images of the Cloud Run job and the Vertex AI job |
| `train_loop.py`, `train_on_vertex.sh` | Trains a candidate and evaluates it against the live model; starts it on Vertex AI and waits |
| `gate.py` | The promotion gate, with gaps for you to fill. `gate_solution.py` is the filled-in version. |
| `promote.py` | Fetches the candidate's checkpoint for the API image and, once it is deployed, moves the alias `production` to it |
| `loop_workflow*.yaml` | The GitHub Actions workflow of the automated loop: with gaps for you to fill, filled in, and with a human approval |
| `test_gate.py`, `test_loop.py` | Tests for the gate, the landing, the export, the pipeline and the trainer |

The scripts that run on your laptop need a few more packages: Prefect and pandera for the pipeline, W&B, and the Label
Studio SDK. If you work inside a clone of the course repository, `uv sync --group exercises` already has them.
Otherwise, add them to the environment you set up in [System monitoring](monitoring.md), with the versions the job
images use:

```bash
uv add -r jobs.requirements.txt label-studio-sdk==2.0.5
```

Every new terminal needs the same settings. The first exercise that uses the cloud has them in full; when you open a
new terminal later, set them again:

```bash
export PROJECT=$(gcloud config get-value project) REGION=europe-west1 ZONE=europe-west1-b
export BUCKET=$PROJECT-monitoring DATA_BUCKET=$PROJECT-data
export DATA_ROOT=gs://$PROJECT-data REPO=$REGION-docker.pkg.dev/$PROJECT/monitoring
export WANDB_PROJECT=s8-monitoring
```

### ❔ Exercises

1. Before anything is trained, decide how a candidate will be judged. The **holdout set** is a fixed set of real photos
    that is used for one thing only: to compare a candidate with the live model. It is never trained on, so it measures
    how well a model works on photos it has not seen. If even one holdout photo slipped into the training data, the
    candidate would be measured partly on what it memorised, and would look better than it is. Nothing in the result
    would show it.

    That is why the holdout set never enters `raw/`, which every training run is built from. It lives in its own folder
    next to it, `holdout/`, which the pipeline never reads. And because the photos you send to the API end up in the
    production window, `label_batch.py` refuses to land any image from the window that is a copy of a holdout photo.

    Take about 10 new photos of your own hand per class with your phone: rock, paper and scissors, in different places
    and light. Use new photos, not the ones in `my_photos/` from Data drifting: those are in your production window, and
    you are about to label them as training data. Sort them into one folder per class, the same layout as in
    [Deployment testing](deployment_testing.md):

    ```txt
    photos/
    └── holdout/
        ├── paper/
        ├── rock/
        └── scissors/
    ```

    If you already have `photos/holdout/` from Deployment testing, use it.

2. Look at how `label_batch.py` recognises a holdout photo in the window: `fingerprint`, `select` and
    `HOLDOUT_TOLERANCE`. Why doesn't it compare the files' SHA-256 hashes, which would be exact and simpler?

    ??? example "Landing a window: `label_batch.py`"

        ```python linenums="1" title="label_batch.py"
        --8<-- "s8_monitoring/exercise_files/monitoring_stack/label_batch.py"
        ```

    ??? success "Solution"

        The window never holds the file you sent. The API decodes the upload, applies the rotation, drops the
        metadata, shrinks the image to at most 512 pixels and stores it as PNG (exercise 2 of
        [Measuring drift](data_drifting.md#measuring-drift) in Data drifting). A holdout photo sent as traffic comes
        back as a different file with a different hash, so a hash comparison would never find it.

        `fingerprint` compares what the model sees instead: both images preprocessed to 64 x 64 pixels. We measured a
        mean difference of about 0.001 between a photo and the copy the API stored of it, and at least 0.03 between two
        different photos of hands on the same background, so `HOLDOUT_TOLERANCE` of 0.01 separates them. It also
        catches near-copies, such as two neighbouring frames of a video, which is what you want: they would leak just
        as much.

3. The loop keeps its data in a bucket of its own, `gs://$PROJECT-data`, laid out the way the pipeline expects it:

    | Path in `gs://$PROJECT-data/` | What it holds |
    | --- | --- |
    | `raw/images/<batch>/*.png` | The images, one folder per batch. Written once, never changed. |
    | `raw/labels/<batch>/labels.csv` | The label snapshot of a batch: image, label, annotator, labeled_at |
    | `processed/` | The image table and the tensors. Rebuilt from all of `raw/` by every pipeline run |
    | `holdout/<class>/*` | The holdout set. The pipeline never reads it. |
    | `evaluations/<id>.json` | One per training run: the candidate and the live model on the holdout set |

    A batch with images but no label snapshot yet is a **pending batch**: the pipeline skips it. `raw/` is
    append-only: a batch is added once, a label snapshot is written once, and nothing in it is ever edited or deleted.
    When something in a batch is wrong, the fix is a reviewed rule in the pipeline's git-tracked rules file, so that the
    raw data stays what it was and the fix has an author, a reason and a review.

    The data has a bucket of its own because the API's service account may create objects in the window bucket,
    `gs://$BUCKET`. In a separate bucket, it has no access to the training data at all.

    The pipeline is `pipeline.py`, with one command, `build`. It rebuilds `processed/` from all of `raw/`, and
    logs the result to W&B as a versioned artifact, `rps-processed`. The flow `build` calls one task per step, pandera
    validates the image table, and two W&B runs record the lineage: which raw data became which processed data.

    !!! warning "This part costs money"

        The data bucket costs cents. The Cloud Run job and the Vertex AI job later in this module are billed per second
        while they run, a few cents per run. The VM and the Cloud Run service from System monitoring are still what you
        pay for most.

    Create the data bucket with object versioning, so that a replaced file in `processed/` can still be found, and
    upload the holdout set (about a minute):

    ```bash
    export PROJECT=$(gcloud config get-value project) REGION=europe-west1 ZONE=europe-west1-b
    export BUCKET=$PROJECT-monitoring DATA_BUCKET=$PROJECT-data
    export DATA_ROOT=gs://$PROJECT-data REPO=$REGION-docker.pkg.dev/$PROJECT/monitoring
    export WANDB_PROJECT=s8-monitoring
    gcloud storage buckets create $DATA_ROOT --location=$REGION --uniform-bucket-level-access --public-access-prevention
    gcloud storage buckets update $DATA_ROOT --versioning
    gcloud storage cp -r photos/holdout $DATA_ROOT/
    gcloud storage ls $DATA_ROOT/holdout/
    ```

4. Land the two batches of the course data in `raw/`, once, if the bucket is new: batch-000, the training images, with
    their labels, and batch-001, the 150 held-back images, with the reference labels that come with the dataset. These
    are the same two batches as in [Data version control](../s2_organisation_and_version_control/dvc.md). This uploads
    about 200 MB and takes a minute or two. `--no-clobber` never replaces an object that exists:

    ```bash
    uvx --from huggingface_hub hf download skaftenicki/rock-paper-scissors --repo-type dataset --revision v1 \
        --local-dir data/rps --include "images/*" --include "labels/*" --include "reference/*"
    gcloud storage cp -r --no-clobber data/rps/images/batch-000 data/rps/images/batch-001 $DATA_ROOT/raw/images/
    gcloud storage cp --no-clobber data/rps/labels/batch-000/labels.csv $DATA_ROOT/raw/labels/batch-000/labels.csv
    gcloud storage cp --no-clobber data/rps/reference/batch-001/labels.csv $DATA_ROOT/raw/labels/batch-001/labels.csv
    ```

    If you open one of these two label files, you will see that the paths in the `image` column start with `bronze/`.
    That is an older name for the `raw/` folder, and the pipeline reads it as `raw/`.

5. Run the pipeline once on your laptop, against the bucket, with your own Google login and W&B. This builds the first
    `rps-processed` artifact. It takes a minute or two, most of it reading 2,520 images from the bucket:

    ```bash
    uv run python pipeline.py build --data-root $DATA_ROOT
    ```

    Look at the two runs in your W&B project, `log-raw` and `build-processed`, and at the lineage of `rps-processed`.
    Why is `rps-raw` a reference artifact, while `rps-processed` holds files?

    ??? example "The pipeline: `pipeline.py`"

        ```python linenums="1" title="pipeline.py"
        --8<-- "s8_monitoring/exercise_files/monitoring_stack/pipeline.py"
        ```

    ??? success "Solution"

        The log ends with:

        ```txt
        batch-000: 2370 images, 2370 labels
        batch-001: 150 images, 150 labels
        processed: 2520 images, {'train': 2010, 'val': 259, 'test': 251}
        ```

        `raw/` is append-only and grows with every batch: copying it into W&B on every run would store the same images
        again and again. A reference artifact records the name and checksum of every object, and, because the bucket
        has versioning, the version of each, so the exact raw data that a run used can still be found later without
        copying it. `processed/` is rebuilt, and overwritten, on every run: the copy in W&B is the only place where an
        old version survives for sure, and it is what training downloads.

6. Labelling is the one step of the loop that a human always does. The tool is [Label Studio](https://labelstud.io/),
    run locally in Docker. It reads the images straight from the bucket, in **proxy mode**: Label Studio fetches each
    image with your own Google login and passes it on to your browser. The alternative, pre-signed URLs, lets the
    browser fetch from the bucket directly, but a URL can only be signed with a service account's key, and this course
    creates no keys. So Label Studio gets no key: it uses the Application Default Credentials you set up in [Using the
    cloud](../s6_the_cloud/using_the_cloud.md), mounted read-only into the container.

    `label_batch.py` lands a span of the production window as a new pending batch, `raw/images/<batch>/<id>.png`,
    named by the ids the API made, and creates a Label Studio project for it. After you have labelled every image,
    `export_labels.py` exports the labels and writes them as the batch's **label snapshot**,
    `raw/labels/<batch>/labels.csv`, once.

    Start Label Studio. The first start pulls the image (about 1.5 GB); after that it takes about a minute to start:

    ```bash
    gcloud auth application-default login     # only if you haven't before
    docker volume create label-studio-data
    docker run -d --name label-studio -p 127.0.0.1:8080:8080 -v label-studio-data:/label-studio/data \
        -v ~/.config/gcloud/application_default_credentials.json:/adc.json:ro \
        -e GOOGLE_APPLICATION_CREDENTIALS=/adc.json -e GOOGLE_CLOUD_PROJECT=$PROJECT \
        heartexlabs/label-studio:1.23.2
    ```

    The port is published on `127.0.0.1` only: sign-up is open and the container reads your buckets with your own
    Google login, so anyone on the same network could otherwise create an account and use it to reach your data.

    On Windows, the credentials file is `%APPDATA%\gcloud\application_default_credentials.json`. On Linux, only you can
    read the file, and the container runs as another user: add `--user root` to the `docker run` command, or the
    images won't load.

    Open <http://localhost:8080>, *Sign up* with any e-mail address and password (the account only exists in your
    container), then open the menu behind your initials at the top right: *Account & Settings* → *Personal Access
    Token* → *Create New Token*. Copy the token, and keep it in your terminal:

    ```bash
    read -rs LABEL_STUDIO_API_KEY     # paste the token, then press Enter
    export LABEL_STUDIO_API_KEY
    ```

7. Find the span of the window that holds your photos: the replay of `my_photos/` against the cloud API in Data
    drifting. The newest objects are listed last; the times are in UTC:

    ```bash
    gcloud storage ls -l "gs://$BUCKET/production/**.json" | sort -k 2 | tail -n 40
    ```

    Then check what `label_batch.py` would land, with a span around your replay (your times will differ):

    ```bash
    uv run python label_batch.py --window gs://$BUCKET --since 2026-12-22T09:20 --until 2026-12-22T09:30 \
        --batch batch-002 --data-root $DATA_ROOT --dry-run
    ```

    The count should match the number of photos you sent. If it is far larger, the span includes control traffic or
    the test set; narrow it. Never land the test set: it would end up in training. What does `--dry-run` print for
    a photo that is also in your holdout set?

    ??? success "Solution"

        For example, when we sent one of the holdout photos along with nine others:

        ```txt
        10 images in the window from 2026-12-22T10:00:00+00:00 to 2026-12-22T11:00:00+00:00
        skipped d15c1a8f2cef4314b04e0c00d1585c48: a copy of holdout/paper/0Uomd0HvOB33m47I.jpg
        would land 9 images as raw/images/batch-002/
        ```

8. Land the batch and create its project: the same command without `--dry-run` (about 15 seconds). Then open the URL
    it prints, click *Label All Tasks*, and label every image: click the class, or press ++1++, ++2++ or ++3++, then
    *Submit*. About 30 photos take five minutes. Run the same `label_batch.py` command a second time. What happens,
    and why?

    ??? success "Solution"

        ```txt
        landed 9 images in gs://<project>-data/raw/images/batch-002/ (a pending batch)
        label them at http://localhost:8080/projects/1/data
        ```

        The second run stops with `Label Studio already has a project batch-002`, and even without that check, `land`
        would refuse: `raw/images/batch-002/ already exists: raw/ is append-only, choose a new batch name`. Every object
        is also written create-only, so two runs racing each other can't overwrite an image either. A window image that
        is already in `raw/`, in any batch, is skipped, so two overlapping spans never land the same image twice. So is
        a second copy of the same image: the API stores the same upload as the same bytes, so a photo you replayed twice
        would otherwise land twice, and the pipeline refuses the same image twice. In *Settings* → *Cloud Storage* of
        the project, the source storage shows the bucket, and *Use pre-signed URLs (On) / Proxy through the platform
        (Off)* is off: proxy mode.

9. Fill in the four `TODO`s in `export_labels.py`. The export comes from outside your code, so check it as you would a
    request to your API: every task must point to an image of this batch in this bucket, have exactly one annotation
    that was not cancelled (skipped), with exactly one known class, and every landed image must be labelled. Then
    change the import in `test_loop.py` from `export_labels_solution` to `export_labels` and run the tests (about 30
    seconds, most of it for the pipeline tests in the same file):

    ```bash
    uv run pytest test_loop.py
    ```

    ??? example "The export with gaps: `export_labels.py`"

        ```python linenums="1" title="export_labels.py"
        --8<-- "s8_monitoring/exercise_files/monitoring_stack/export_labels.py"
        ```

    ??? success "Solution"

        The four gaps are highlighted.

        ```python linenums="1" title="export_labels_solution.py" hl_lines="42-57 80-83"
        --8<-- "s8_monitoring/exercise_files/monitoring_stack/export_labels_solution.py"
        ```

        The image URI must match one pattern exactly, built from the data root and the batch, with the id as 32
        lowercase hexadecimal characters: a URI in another bucket or batch, or with `..` in it, never matches.
        `test_loop.py` tries 21 broken exports, from a task that isn't a dict to a label for an image that was never
        landed, and every one of them must be refused.

10. Write the label snapshot (about 10 seconds), look at it, and try to write it a second time:

    ```bash
    uv run python export_labels.py --batch batch-002 --data-root $DATA_ROOT
    gcloud storage cat $DATA_ROOT/raw/labels/batch-002/labels.csv | head -n 4
    uv run python export_labels.py --batch batch-002 --data-root $DATA_ROOT
    ```

    Label Studio can also write annotations to a bucket by itself: *Add Target Storage* under *Settings* → *Cloud
    Storage*. Why don't we use that for the snapshot?

    ??? success "Solution"

        ```txt
        wrote gs://<project>-data/raw/labels/batch-002/labels.csv: 9 labels, {'paper': 4, 'rock': 2, 'scissors': 3}
        image,label,annotator,labeled_at
        raw/images/batch-002/08dd7e63ff3242c2a298775f8cbe3f15.png,paper,label-studio:1,2026-12-22T10:33:04Z
        raw/images/batch-002/0ae4d89613cb4bfaaeee4b1e4675e826.png,scissors,label-studio:1,2026-12-22T10:34:15Z
        raw/labels/batch-002/labels.csv exists: a label snapshot is written once and never changed
        ```

        A target storage mirrors Label Studio: it writes each annotation when it is submitted, again when it is
        updated, and *Sync* writes all of them again from scratch. Its files change whenever someone touches the
        project, so it is no snapshot: you could not say which labels a model was trained on. It also writes Label
        Studio's own JSON, one file per annotation, not the `labels.csv` the pipeline reads, and it needs write access
        to the bucket. `export_labels.py` writes once, in the pipeline's format, and only after the whole batch passed
        its checks. A wrong label found later is fixed with a rule in the pipeline, not by exporting again.

## Retraining and promoting by hand

Your labelled batch is in `raw/` now. In this part you take it through the rest of the loop by hand. The pipeline
rebuilds the training data, a training job trains a candidate and evaluates both models, the gate decides, and you
deploy the candidate if the gate promotes it.

### ❔ Exercises

1. The pipeline runs in the cloud as a **Cloud Run job**: a container that runs to completion and exits, instead of a
    service that waits for requests. It runs as its own service account, `loop-jobs`, which the training job uses too:

    | Who | Service account | Role | What it allows |
    | --- | --- | --- | --- |
    | Pipeline and training | `loop-jobs` | `roles/storage.objectAdmin` on the data bucket | Read `raw/` and the holdout set; replace `processed/`; write evaluations |
    | Training | `loop-jobs` | `roles/storage.objectCreator` on the window bucket | Add the candidate's reference features next to the window |
    | Pipeline and training | `loop-jobs` | `roles/secretmanager.secretAccessor` on the secret `wandb-api-key` | Read the W&B API key |
    | Pipeline and training | `loop-jobs` | `roles/artifactregistry.reader` on the repository | Pull the images |

    The job runs the pipeline unchanged: the same image entrypoint and the same command as on your laptop. The image
    keeps no state: every run reads `raw/` from the bucket. Prefect needs an API to record its runs in; without one it
    starts a temporary server inside the container for the length of the run, which is enough for a job. The dockerfile
    gives that server 60 seconds to start (`PREFECT_SERVER_EPHEMERAL_STARTUP_TIMEOUT_SECONDS`), because a single CPU can
    take longer than Prefect's default.

    Create the service account, store your W&B API key as a secret, and give the account its roles (about a minute).
    Copy the key from <https://wandb.ai/authorize>; `read -rs` keeps it out of your shell history:

    ```bash
    gcloud services enable secretmanager.googleapis.com aiplatform.googleapis.com
    gcloud iam service-accounts create loop-jobs --display-name="Loop jobs: pipeline and training"
    read -rs WANDB_KEY     # paste the key, then press Enter
    printf %s "$WANDB_KEY" | gcloud secrets create wandb-api-key --data-file=-
    unset WANDB_KEY
    export JOBS_SA=loop-jobs@$PROJECT.iam.gserviceaccount.com
    gcloud storage buckets add-iam-policy-binding $DATA_ROOT --role=roles/storage.objectAdmin \
        --member=serviceAccount:$JOBS_SA
    gcloud storage buckets add-iam-policy-binding gs://$BUCKET --role=roles/storage.objectCreator \
        --member=serviceAccount:$JOBS_SA
    gcloud secrets add-iam-policy-binding wandb-api-key --role=roles/secretmanager.secretAccessor \
        --member=serviceAccount:$JOBS_SA
    gcloud artifacts repositories add-iam-policy-binding monitoring --location=$REGION \
        --role=roles/artifactregistry.reader --member=serviceAccount:$JOBS_SA
    ```

    As in Data drifting, if a binding fails because the account does not exist yet, wait a few seconds and run it
    again.

2. Build and push the pipeline image (a few minutes the first time: the image is about 2 GB, of which torch is most),
    and create the job:

    ```bash
    docker build --platform linux/amd64 -f pipeline.dockerfile -t $REPO/pipeline:v1 .
    docker push $REPO/pipeline:v1
    gcloud run jobs create rps-pipeline --image=$REPO/pipeline:v1 --region=$REGION \
        --args=build,--data-root,$DATA_ROOT --service-account=$JOBS_SA \
        --set-secrets=WANDB_API_KEY=wandb-api-key:latest --set-env-vars=WANDB_PROJECT=$WANDB_PROJECT \
        --max-retries=0 --cpu=1 --memory=2Gi --task-timeout=30m
    ```

    `--max-retries=0`: a failed run is reported as failed, not quietly tried again. The data won't change between
    tries.

3. Run the job and wait for it (2 to 3 minutes), then read its log:

    ```bash
    gcloud run jobs execute rps-pipeline --region=$REGION --wait
    gcloud logging read 'resource.type="cloud_run_job" AND resource.labels.job_name="rps-pipeline"' \
        --limit=30 --format='value(textPayload)'
    ```

    Where do the two minutes go? Your batch-002 is in the log now: why wasn't it in the run of exercise 5 in the first
    part?

    ??? success "Solution"

        On the full data (2,520 images) with 1 CPU, we measured, from the start of the execution: about 35 seconds
        until the container ran, 15 seconds for Prefect's temporary server to start, and 55 seconds for the flow,
        almost all of it reading and decoding the images from the bucket. Building `processed/` took about 2
        seconds. The log shows, newest last:

        ```txt
        prefect - Starting temporary server on http://127.0.0.1:8272
        Task run 'read_raw-0bc' - batch-000: 2370 images, 2370 labels
        Task run 'read_raw-0bc' - batch-001: 150 images, 150 labels
        Flow run 'unbreakable-iguana' - processed: 2520 images, {'train': 2010, 'val': 259, 'test': 251}
        Container called exit(0).
        ```

        plus a line for batch-002 with your photos. In the earlier run, batch-002 did not exist yet. Had you run it
        between landing and export, it would have said `batch-002 pending: 9 images, no labels` and skipped it: a
        half-labelled batch never reaches training. The run worked with 1 GiB of memory as well; 2 GiB leaves room for
        more data.

4. A batch that breaks the rules must fail the run, visibly. Try it locally, on a tiny `raw/` of three images, one of
    them labelled `lizard`:

    ```bash
    mkdir -p demo/raw/images/batch-000 demo/raw/labels/batch-000
    cp data/rps/images/batch-000/rock01-00[0-2].png demo/raw/images/batch-000/
    cat > demo/raw/labels/batch-000/labels.csv <<'EOF'
    image,label,annotator,labeled_at
    raw/images/batch-000/rock01-000.png,rock,me,2026-12-22T10:00:00Z
    raw/images/batch-000/rock01-001.png,lizard,me,2026-12-22T10:00:00Z
    raw/images/batch-000/rock01-002.png,rock,me,2026-12-22T10:00:00Z
    EOF
    WANDB_MODE=disabled uv run python pipeline.py build --data-root demo; echo "exit code $?"
    ```

    Then fix it the way a real bad batch is fixed: with a rule, not by editing the label file. Here the rule goes into
    a copy of the rules file:

    ```bash
    cp data_rules.csv demo/rules.csv
    echo "raw/images/batch-000/rock01-001.png,relabel,rock,lizard is not a class; the image shows rock" \
        >> demo/rules.csv
    WANDB_MODE=disabled uv run python pipeline.py build --data-root demo --rules demo/rules.csv; echo "exit code $?"
    rm -r demo
    ```

    What does the failed run print, and what would a Cloud Run job do with it? In your real loop, where does the
    rule go, and what has to happen before the job uses it?

    ??? success "Solution"

        pandera collects every problem (`lazy=True`), the task and the flow fail, and the script exits with 1:

        ```txt
        validation failed, 1 problems:
        column                               check failure_case                                path
         label isin(('paper', 'rock', 'scissors'))       lizard raw/images/batch-000/rock01-001.png
        exit code 1
        ```

        We ran this in a Cloud Run job, with a `lizard` in a batch in the bucket: the log ends with the same
        table and `Container called exit(1).`, `gcloud run jobs execute --wait` exits with 1, and the execution is
        marked failed in the console. Nothing is written to `processed/` or W&B, so training keeps using the last good
        version.

        In the real loop, the rule goes into the pipeline's rules file in your repository, `data_rules.csv`, through a
        pull request that someone reviews: the rule says which image, what to do (`drop` or `relabel`), and why. The
        image bakes the rules file in, so the image has to be rebuilt and pushed (seconds: only the last layer changes)
        and the job updated with `gcloud run jobs update rps-pipeline --image=...`. We did that too: the next run
        passed, with the image relabelled in the image table. `raw/` still holds what the annotator chose, and the
        history of why it changed is in git.

5. Training runs as a **Vertex AI custom job**, as in [Using the cloud](../s6_the_cloud/using_the_cloud.md#training): a
    container on a machine that exists only while the job runs. `train_loop.py` does everything that needs the training
    data or the models, in one place:

    1. It takes `rps-processed:latest` from W&B, the versioned output of the pipeline.
    2. It trains a candidate from scratch with the recipe of `train.py`, logs it as `rps-classifier` and links it to the
        registry, without the alias `production`: it is not live until the gate says so.
    3. In a second W&B run, it evaluates the candidate and the live model (the alias `production`) on the holdout set.
    4. It writes the candidate's reference features next to the window, so that the drift job has them the moment the
        candidate goes live.
    5. It writes the evaluation, `evaluations/<id>.json`, create-only. This is what the gate reads.

    *Every batch counts the same.* The training data is mostly computer-generated hands: about 1,900 training images
    from batch-000 and 120 from batch-001, against a few dozen of your photos. Sampled uniformly, a photo is about one
    image in a hundred, and the model barely learns from them. `train_loop.py` instead draws each epoch so that every
    batch contributes the same share: with three batches, a third of every epoch comes from your photos. Each photo is
    drawn many times per epoch, and the augmentation makes every draw a little different. The tensors don't say which
    batch a row is from, so `train_loop.py` looks it up in the image table, which is in the same artifact and has its
    rows in the same order. We measured on 150 real photos of hands, with 8 photos per class as the new batch:

    | Training data (10 epochs from scratch) | Real-photo holdout accuracy | CGI test accuracy |
    | --- | --- | --- |
    | Live model: batch-000 only | 0.36 | 0.93 |
    | batch-000 and 24 photos, sampled uniformly | 0.39 | not measured |
    | batch-000 and 24 photos repeated 40 times (`train_candidate.py` in Deployment testing) | 0.87 | not measured |
    | batch-000, batch-001 and 24 photos, every batch the same share (`train_loop.py`) | 0.85 | 0.78 |

    The W&B key reaches the job differently than the Cloud Run job's: a Vertex AI custom job can't take secrets as
    environment variables, so `train_loop.py` reads `wandb-api-key` from Secret Manager itself, as the job's service
    account, at the start.

    Build and push the trainer image. It shares most of its layers with the pipeline image, so this takes a minute or
    two. It copies your `drift.py` from Data drifting: the candidate's reference features are computed with your
    `image_features`.

    ```bash
    docker build --platform linux/amd64 -f trainer.dockerfile -t $REPO/trainer:v1 .
    docker push $REPO/trainer:v1
    ```

6. Read `train_on_vertex.sh`, then start a training run and wait for it. The evaluation's name is yours to choose; the
    workflow later uses the run's id. Vertex AI first has to find and start a machine, which can take from a few
    minutes to over ten; the training itself takes a few minutes:

    ```bash
    export EVALUATION=$DATA_ROOT/evaluations/manual-$(date +%Y%m%d-%H%M).json
    bash train_on_vertex.sh $EVALUATION
    gcloud storage cat $EVALUATION
    ```

    ??? example "Training and evaluation: `train_loop.py` and `train_on_vertex.sh`"

        ```python linenums="1" title="train_loop.py"
        --8<-- "s8_monitoring/exercise_files/monitoring_stack/train_loop.py"
        ```

        ```bash linenums="1" title="train_on_vertex.sh"
        --8<-- "s8_monitoring/exercise_files/monitoring_stack/train_on_vertex.sh"
        ```

    Which accuracies does your evaluation show? Open the run in `wandb_run` and its lineage in W&B: how do you get
    from the candidate model back to the raw images?

    ??? success "Solution"

        With 150 real photos as the holdout set, the loop's own code gave the live model 0.36 and the candidate 0.85.
        Your holdout set has about 30 photos, so your numbers move in steps of 0.033 and differ from ours. An
        evaluation has this form (the accuracies here are an example):

        ```json
        {
          "holdout": {"uri": "gs://<project>-data/holdout", "n": 30, "sha256": "…"},
          "candidate": {"model_version": "sha-…", "artifact": "wandb-registry-model/rps-classifier:v2",
                        "accuracy": 0.8667, "n": 30},
          "live": {"model_version": "sha-1dcf1ae5", "artifact": "wandb-registry-model/rps-classifier:v1",
                   "accuracy": 0.3333, "n": 30},
          "wandb_run": "https://wandb.ai/…",
          "training_data": "rps-processed:v1"
        }
        ```

        The lineage runs backwards from the candidate: `rps-classifier` was logged by a `train` run, which used
        `rps-processed`, which was logged by `build-processed`, which used `rps-raw`: a reference to the objects, with
        their versions, in `raw/`. The `evaluate` run used both
        models, so the evaluation is in the lineage as well.

7. Training on your photos lowered the accuracy on the computer-generated test set, from 0.93 to 0.78 in our run, while
    the accuracy on real photos more than doubled. Is the candidate better? Who decides what "better" means?

    ??? success "Solution"

        The gate only sees the holdout set, so the holdout set defines "better". Ours holds real photos, because those
        are what the users send, so the candidate is better: it got worse on images nobody sends. If the CGI images
        still mattered, for example because another client sends them, they would have to be in the holdout set too,
        or the gate would need a second rule ("and no worse than X on the test set"). Choosing the holdout set is a
        product decision. The gate does not protect anything that is missing from it.

8. The **promotion gate** is the decision in the loop: does the candidate replace the live model? It is a pure function,
    `decide(candidate, live)`, that takes the holdout metrics of both models and returns `"promote"` or `"keep"`. It
    reads no files and calls no services, so it can be tested completely in milliseconds, and the same function decides
    on your laptop and in the workflow. The CLI around it, `python gate.py evaluation.json`, prints the decision with a
    reason and, in GitHub Actions, writes `decision=promote` or `decision=keep` to the step's outputs. It exits 0 for
    both, and treats a missing or broken evaluation as `keep`, so that the workflow only has to branch on the decision.

    Fill in the two `TODO`s in `gate.py`. Keep the live model unless both metrics are valid, come from the same number
    of holdout images, and the candidate is better by more than `MIN_GAIN`. Then change the import in `test_gate.py`
    from `gate_solution` to `gate`, run the tests (under a second), and run the gate on your evaluation:

    ```bash
    uv run pytest test_gate.py
    gcloud storage cp $EVALUATION evaluation.json
    uv run python gate.py evaluation.json
    ```

    ??? example "The gate with gaps: `gate.py`"

        ```python linenums="1" title="gate.py"
        --8<-- "s8_monitoring/exercise_files/monitoring_stack/gate.py"
        ```

    ??? success "Solution"

        The two gaps are highlighted.

        ```python linenums="1" title="gate_solution.py" hl_lines="27-34 39-45"
        --8<-- "s8_monitoring/exercise_files/monitoring_stack/gate_solution.py"
        ```

        The tests check that a clearly better candidate is promoted, that a worse, an equal and a slightly better one
        are kept, that 18 kinds of missing or invalid metrics, on either side, keep the live model (`None`, a string,
        `NaN`, an accuracy of 1.5, `True`, which Python counts as 1, ...), that two different holdout sizes are never
        compared, and that the CLI writes the decision for GitHub Actions and turns a broken file into `keep`.

9. Why `MIN_GAIN`, and why 0.05? What would you change if your holdout set had 1,000 photos?

    ??? success "Solution"

        On 30 photos, accuracy moves in steps of 1/30 = 0.033, and chance alone moves it by a step or two. The standard
        error of an accuracy p measured on n photos is:

        ```txt
        SE = √(p · (1 − p) / n)
        p = 0.8, n = 30:    √(0.8 · 0.2 / 30)   ≈ 0.07
        p = 0.8, n = 1000:  √(0.8 · 0.2 / 1000) ≈ 0.013
        ```

        Without a margin, a candidate that is one lucky photo ahead would replace the live model, and the next run
        could swap them back. 0.05 asks for at least two more correct photos. This does not make the comparison
        significant. It only stops the gate from flapping on the smallest differences. A large gain, like 0.33 against
        0.87, is far beyond it. With 1,000 photos the margin could shrink to what a deploy is worth to you. A better
        test compares the two models on the same photos: on how many photos one model is right and the other wrong
        (McNemar's test). A larger holdout set helps most: every photo you add makes the gate's decision more
        reliable.

10. **Promotion** is two things: deploying the candidate, as an outright revision swap (the new revision of
    `classifier-api` gets all traffic at once), and moving the W&B alias `production` to it. `promote.py` does its part
    in two steps around the deploy, and both first ask the gate again: they change what is live, so they don't trust
    their caller to have asked. `promote.py fetch` downloads the candidate's checkpoint to `models/model.pth` and checks
    that its version is the one the evaluation measured. `promote.py alias` moves the alias, after the deploy: if the
    deploy fails, the alias stays on the model that still answers the requests, and the registry never claims a model is
    live that isn't. It needs only `wandb`, so in the workflow it runs without the rest of the project's dependencies.

    Fetch the candidate, build, push and deploy the API image with it, and then move the alias (a few minutes).
    `gcloud run deploy` with only `--image` keeps everything else of the service: its service account, `STORAGE_URI`
    and its scaling:

    ```bash
    uv run python promote.py fetch evaluation.json
    export MODEL_VERSION=$(uv run python -c \
        "from model import load_checkpoint; print(load_checkpoint('models/model.pth')[1])")
    docker build --platform linux/amd64 -f api.dockerfile -t $REPO/classifier-api:$MODEL_VERSION .
    docker push $REPO/classifier-api:$MODEL_VERSION
    gcloud run deploy classifier-api --image=$REPO/classifier-api:$MODEL_VERSION --region=$REGION
    uv run python promote.py alias evaluation.json
    export API_URL=$(gcloud run services describe classifier-api --region=$REGION --format='value(status.url)')
    curl -s $API_URL/health
    ```

    ??? example "Promotion: `promote.py`"

        ```python linenums="1" title="promote.py"
        --8<-- "s8_monitoring/exercise_files/monitoring_stack/promote.py"
        ```

    What does `/health` report? What happens to the drift job's next run, and what has to be true for it to work
    without you running `reference.py`?

    ??? success "Solution"

        `/health` reports the candidate's model version, the same as `MODEL_VERSION` and the evaluation's
        `candidate.model_version`: the image is tagged with the version of the model inside it. The registry shows the
        alias `production` on the new version.

        From now on, the window's records carry the new model version, and the drift job compares them with the
        reference data of that version. `train_loop.py` already stored the candidate's reference features in
        `gs://$BUCKET/reference-features/<version>.npz` when it trained it, so the drift job finds them; you don't run
        `reference.py` by hand. What changes on the dashboard is mostly the model layer: the new model no longer piles
        your photos into one class, so the PSI of the predicted classes drops. The KS statistics of the image
        features move little, because the reference data is still mostly computer-generated hands.

11. Send your holdout photos as traffic, and look at the answers and the dashboard:

    ```bash
    uv run python traffic.py photos/holdout --url $API_URL --malformed-every 0
    ```

    You have now run the loop once, by hand: from a production window to a new live model, through labels, a pipeline
    run, a training job and a gate. Every command in it can safely be run again if it fails.

## Automating the loop

Every command you ran by hand can run without you, except the labelling. So the rest of the loop starts when the labels
are done. In this part you track `raw/` with DVC: after every new label snapshot, `dvc update` records the new version
of the data in a small file, `raw.dvc`. When you push that file, a GitHub Actions workflow takes over. At the end you
add a human approval before the deploy.

### ❔ Exercises

1. The workflow needs a repository to live in. It is not the course repository: it is your own copy of
    `monitoring_stack`, the folder you have worked in since [System monitoring](monitoring.md), as a private repository
    on GitHub.

    Turn your `monitoring_stack` folder into a git repository and push it to a new private repository on GitHub. Check
    `.gitignore` first: it must keep out the data, the models, the window and every photo. The course's file has
    these lines; if your copy is older, add the ones it misses:

    ```txt
    data/
    models/
    storage/
    artifacts/
    wandb/
    my_photos/
    photos/
    .venv/
    __pycache__/
    ```

    If you worked in your clone of the course repository so far, copy the folder out of it first
    (`cp -r s8_monitoring/exercise_files/monitoring_stack ~/monitoring_stack`, then your `data/`, `models/` and photos
    with it): it has to become a repository of its own. Then set up an environment in it, with the commands at the start
    of [System monitoring](monitoring.md) and of this module.

    ```bash
    cd ~/monitoring_stack
    git init -b main
    git add .
    git status          # only code and configuration: no images, no .pth files, no .venv
    git commit -m "Monitoring stack"
    gh repo create rps-loop --private --source=. --push
    ```

    What must never end up in this repository, and why?

    ??? success "Solution"

        * *Photos*: the production window, your own photos in `my_photos/` and the holdout set in `photos/`. They
            are photos of people's hands, sent to your API: personal data, which a git history keeps forever, even
            after you delete the file. The holdout set has one more reason: it is only worth something as long as no
            training run can see it.
        * *Models and data*: they are large, and they already have a home that records where they came from: the
            W&B registry and the data bucket. A second copy in git would only drift away from them.
        * *Credentials*: no key file, token or password. The workflow gets its Google identity through Workload
            Identity Federation and its W&B key from a repository secret, as you will see below.

2. In [Data version control](../s2_organisation_and_version_control/dvc.md) you changed the data yourself, in a folder on
    your laptop, and `dvc add` recorded each version. Here the data doesn't arrive through your laptop: `label_batch.py`
    and `export_labels.py` write it straight to the bucket. For that case DVC has
    [`dvc import-url`](https://doc.dvc.org/command-reference/import-url), which tracks data where it already is. With
    `--version-aware` it records the version that the bucket itself keeps of every object, which works because you
    turned on object versioning, and with `--no-download` it leaves the data in the bucket.

    Add DVC to your environment, track `raw/`, and push the result. Importing 2,500 images takes about 15 seconds,
    because DVC only lists them:

    ```bash
    uv add dvc dvc-gs
    uv run dvc init
    uv run dvc remote add -d data $DATA_ROOT
    uv run dvc remote modify data version_aware true
    uv run dvc import-url --version-aware --no-download remote://data/raw raw
    git add .dvc .dvcignore raw.dvc .gitignore pyproject.toml uv.lock
    git commit -m "Track the raw data with DVC"
    git push
    ```

    Look at `raw.dvc`. What does it hold for each file? Then run `uv run dvc update --no-download raw.dvc`, the
    command that looks for changes in the bucket, and `git status`. What changed, and what will change after your next
    label snapshot?

    ??? success "Solution"

        `raw.dvc` lists every object under `raw/`, with its size and its version in the bucket:

        ```yaml
        deps:
        - hash: md5
          path: remote://data/raw
          fs_config:
            version_aware: true
          files:
          - relpath: images/batch-000/paper01-000.png
            etag: 08e09ebdc5cdfe98031001
            size: 74307
            version_id: '1798753118801760'
        ```

        No image is in git or on your laptop, only this list. `dvc update` changed nothing, because nothing in the
        bucket has changed since the import. After the next label snapshot, `dvc update` adds one entry per new image
        and one for the new `labels.csv`, so `git status` shows `raw.dvc` as modified. That is the signal the
        workflow waits for.

        Every commit of `raw.dvc` is a version of the data. To get the images of an old version, check out its commit
        in a fresh clone and run `uv run dvc pull`: DVC downloads exactly the object versions in the list. In a clone
        that already holds a newer version, use `dvc pull --force`, because DVC won't delete the newer files without it.

3. When do you use `dvc add`, and when `dvc import-url`? And your Cloud Run job runs `pipeline.py` on the bucket: does
    it read the version of the data that `raw.dvc` records?

    ??? success "Solution"

        Use `dvc add` when you change the data yourself, in a folder next to your code, as in Data version control: you
        edit the folder, `dvc add` records it, and `dvc push` uploads it. Use `dvc import-url` when the data arrives in
        the bucket by another route, for example from an application, another team or, here, from the labelling scripts.
        DVC then only records what is there, and there is nothing to push.

        The job doesn't look at `raw.dvc`. It reads whatever is in `raw/` at the moment it runs. That is fine here
        for two reasons. `raw/` is append-only, so what you recorded is still there, unchanged. And only one loop
        runs at a time, so no other run is building `processed/` in between. The worst that can happen is that the
        job also sees a batch you labelled after the push, which is one more batch to learn from. The W&B lineage
        records the exact objects each run used. If objects in `raw/` could change, the pipeline would have to read
        the recorded versions instead.

4. The workflow runs the loop you ran by hand as four jobs, one after the other. Each job is the command you typed, run
    on a GitHub-hosted machine. A push to `main` that changes `raw.dvc` starts it, or *Run workflow* in the *Actions*
    tab:

    ```mermaid
    flowchart TB
        E(["push of raw.dvc"]) --> P[pipeline]
        P --> T[train]
        T --> G[gate]
        G -->|only on promote| D[promote]
    ```

    * `pipeline` runs the Cloud Run job `rps-pipeline`, which rebuilds `processed/` from every labelled batch.
    * `train` runs `train_on_vertex.sh`. Vertex AI trains a candidate, evaluates it and the live model on the holdout
        set, and writes `evaluations/<run>-<attempt>.json`.
    * `gate` runs `gate.py` on that evaluation: promote or keep.
    * `promote` runs only when the gate says promote. It runs `promote.py fetch`, builds, pushes and deploys the API
        image, and then runs `promote.py alias`.

    The workflow needs to act in your Google Cloud project, and it gets no key file for that. Instead it uses **Workload
    Identity Federation** (WIF). Every job asks GitHub for a short-lived OpenID Connect (OIDC) token, signed by GitHub,
    which says "I am a job of a workflow in the repository `you/rps-loop`". Google Cloud checks the signature, checks
    the claims against a condition you set, and hands the job a token for a service account that lasts an hour. No
    secret is stored in the repository, nothing needs rotating, and the token only works during a run of your
    workflow.

    The service account is `loop-deployer`, with only the roles the four jobs need:

    | Role | On | What the workflow does with it |
    | --- | --- | --- |
    | `roles/run.developer` | the project | Execute the `rps-pipeline` job, deploy a new revision of `classifier-api` |
    | `roles/aiplatform.user` | the project | Create the Vertex AI custom job and wait for it |
    | `roles/iam.serviceAccountUser` | the service accounts `loop-jobs` and `classifier-api` | Run the Vertex AI job as `loop-jobs`, and deploy the API as `classifier-api` |
    | `roles/artifactregistry.writer` | the repository `monitoring` | Push the API image |
    | `roles/storage.objectViewer` | the data bucket | Read the evaluation |

    It never writes to the data bucket itself: the pipeline and the training job do that, as `loop-jobs`.

    !!! warning "This part costs money"

        The workflow runs the Cloud Run job and the Vertex AI job from the loop by hand, at the same cost for every run.
        GitHub Actions is free for public repositories; for private ones, GitHub Free includes $12 of runner time a
        month, which is enough for dozens of runs. Each run of the loop takes about half an hour, most of it waiting for
        Vertex AI.

    Set up Workload Identity Federation and the `loop-deployer` service account (about 2 minutes). Run this in your
    `monitoring_stack` folder, so that `gh` knows the repository:

    ```bash
    export PROJECT=$(gcloud config get-value project) REGION=europe-west1 ZONE=europe-west1-b
    export BUCKET=$PROJECT-monitoring DATA_BUCKET=$PROJECT-data
    export DATA_ROOT=gs://$PROJECT-data REPO=$REGION-docker.pkg.dev/$PROJECT/monitoring
    export WANDB_PROJECT=s8-monitoring
    export GITHUB_REPOSITORY=$(gh repo view --json nameWithOwner --jq .nameWithOwner)
    export PROJECT_NUMBER=$(gcloud projects describe $PROJECT --format='value(projectNumber)')
    export DEPLOYER=loop-deployer@$PROJECT.iam.gserviceaccount.com
    export POOL=projects/$PROJECT_NUMBER/locations/global/workloadIdentityPools/github
    gcloud services enable iamcredentials.googleapis.com sts.googleapis.com
    gcloud iam workload-identity-pools create github --location=global --display-name="GitHub Actions"
    gcloud iam workload-identity-pools providers create-oidc github --location=global \
        --workload-identity-pool=github --issuer-uri=https://token.actions.githubusercontent.com \
        --attribute-mapping=google.subject=assertion.sub,attribute.repository=assertion.repository \
        --attribute-condition="assertion.repository == '$GITHUB_REPOSITORY'"
    gcloud iam service-accounts create loop-deployer --display-name="Loop deployer (GitHub Actions)"
    gcloud projects add-iam-policy-binding $PROJECT --member=serviceAccount:$DEPLOYER --role=roles/run.developer
    gcloud projects add-iam-policy-binding $PROJECT --member=serviceAccount:$DEPLOYER --role=roles/aiplatform.user
    gcloud iam service-accounts add-iam-policy-binding loop-jobs@$PROJECT.iam.gserviceaccount.com \
        --member=serviceAccount:$DEPLOYER --role=roles/iam.serviceAccountUser
    gcloud iam service-accounts add-iam-policy-binding classifier-api@$PROJECT.iam.gserviceaccount.com \
        --member=serviceAccount:$DEPLOYER --role=roles/iam.serviceAccountUser
    gcloud artifacts repositories add-iam-policy-binding monitoring --location=$REGION \
        --member=serviceAccount:$DEPLOYER --role=roles/artifactregistry.writer
    gcloud storage buckets add-iam-policy-binding $DATA_ROOT \
        --member=serviceAccount:$DEPLOYER --role=roles/storage.objectViewer
    gcloud iam service-accounts add-iam-policy-binding $DEPLOYER --role=roles/iam.workloadIdentityUser \
        --member="principalSet://iam.googleapis.com/$POOL/attribute.repository/$GITHUB_REPOSITORY"
    ```

    The pool and the provider are both called `github`. The provider trusts tokens from GitHub's issuer, copies the
    claim `repository` into an attribute, and refuses every token whose `repository` is not yours: without the
    condition, any repository on GitHub could present a valid GitHub token to your pool. The last binding lets exactly
    the identities with your repository as their `repository` attribute act as `loop-deployer`.

    Why is this better than creating a key for `loop-deployer` and storing it as a repository secret?

    ??? success "Solution"

        A key is a long-lived password for the service account. It works from anywhere, for anyone who has it, until
        someone deletes it, and a copy can leak through a log, a fork, a laptop or a former team member without
        anyone noticing. With WIF there is no such secret. The token a job gets is valid for an hour, is issued only to
        a run of a workflow in your repository, and every exchange shows up in the project's audit logs. There is
        nothing to rotate, either. Many organisations forbid service account keys outright for these reasons, with
        the organisation policy `iam.disableServiceAccountKeyCreation`.

5. Give the workflow its settings. Variables are for values that aren't secret and are shown in the logs; secrets
    are masked in the logs, and nobody can read them back once set. Only the W&B API key is a secret (find it at
    <https://wandb.ai/authorize>):

    ```bash
    gh variable set GCP_PROJECT --body "$PROJECT"
    gh variable set GCP_REGION --body "$REGION"
    gh variable set WANDB_PROJECT --body "$WANDB_PROJECT"
    gh variable set DEPLOYER_SA --body "$DEPLOYER"
    gh variable set WIF_PROVIDER --body "$POOL/providers/github"
    gh secret set WANDB_API_KEY      # paste the key when asked
    ```

6. Write the workflow. Copy the starter to where GitHub looks for workflows, and fill in the `TODO`s: they are the
    commands you ran by hand, plus what it takes to run them safely in a workflow. Look up what you need in GitHub's
    [workflow syntax](https://docs.github.com/en/actions/reference/workflows-and-actions/workflow-syntax), in
    particular `concurrency`, `jobs.<job_id>.if` and `jobs.<job_id>.outputs`.

    ```bash
    mkdir -p .github/workflows
    cp loop_workflow.yaml .github/workflows/loop.yaml
    ```

    ??? example "The workflow with gaps: `loop_workflow.yaml`"

        ```yaml linenums="1" title="loop_workflow.yaml"
        --8<-- "s8_monitoring/exercise_files/monitoring_stack/loop_workflow.yaml"
        ```

    A few things to notice before you start:

    * `on.push.paths` makes the trigger precise: a push that only changes code doesn't start the loop, one that changes
        `raw.dvc` does. The workflow doesn't need to know which batch is new, because the pipeline always builds from
        every labelled batch and skips the pending ones.
    * `permissions: {}` takes away everything the workflow's own GitHub token could do. Each job then asks for
        `contents: read`, to check out the code, and `id-token: write`, to ask GitHub for the OIDC token.
    * Every job authenticates on its own: jobs run on separate machines and share nothing but their outputs.
    * `gate.py` needs only the standard library, so the runner's `python3` is enough. `promote.py` needs only `wandb`,
        so `uv` installs just that instead of your whole environment with torch.

    Before you push, let [actionlint](https://github.com/rhysd/actionlint) check it; it knows the workflow syntax and
    finds most typos:

    ```bash
    uvx --from actionlint-py actionlint .github/workflows/loop.yaml
    ```

    ??? success "Solution"

        The filled-in gaps are highlighted.

        ```yaml linenums="1" title="loop_workflow_solution.yaml" hl_lines="12-15 46 75-78 105 114 146-148"
        --8<-- "s8_monitoring/exercise_files/monitoring_stack/loop_workflow_solution.yaml"
        ```

        The evaluation's name is made from the run's id and its attempt, `$GITHUB_RUN_ID-$GITHUB_RUN_ATTEMPT`: if you
        rerun the `train` job, it gets a new attempt number and writes a new evaluation instead of failing on the old
        one, which can't be overwritten. `gate` and `promote` read the name from the `train` job's output, so a rerun
        of `promote` alone uses the evaluation its run was gated on.

7. Commit and push the workflow:

    ```bash
    git add .github/workflows/loop.yaml
    git commit -m "Close the loop in GitHub Actions"
    git push
    ```

    Open the *Actions* tab of `rps-loop`. Did the push start a run? Now start the loop by hand, from the *Actions* tab
    (*loop* → *Run workflow*) or with the command below, and follow the run (roughly half an hour). Each job's summary
    is shown on the run's page. How does the run end, and why does it most likely keep the live model?

    ```bash
    gh workflow run loop.yaml
    ```

    ??? success "Solution"

        The push starts nothing: it changed `loop.yaml`, not `raw.dvc`. That is what you want, because a new comment
        in the workflow is no reason to retrain. `workflow_dispatch` is there for the cases where you do want a run
        without new data: a first test, or a rerun after you fixed something.

        The run ends green. It rebuilds `processed/` from the same raw data as before, trains a new candidate on it, and
        compares it with the live model, which is the one you promoted by hand from that same data. Training starts from
        a fixed seed, so the candidate is usually the very same model, with the same model version and the same
        accuracy. The candidate isn't better by more than `MIN_GAIN`, so the gate says keep, the `promote` job is
        skipped, and the summary shows both accuracies. A green run that promotes nothing is a loop that worked and
        found nothing to do. A red run means something is broken.

8. The steps read the evaluation's name from an environment variable: `EVALUATION: ${{ needs.train.outputs.evaluation }}`
    under `env:`, and then `"$EVALUATION"` in the `run:`. Why not write `${{ needs.train.outputs.evaluation }}` directly
    in the `run:`?

    ??? success "Solution"

        `${{ }}` is replaced by GitHub *before* the shell sees the script: the value becomes part of the program. A
        value like `x"; gcloud storage rm -r gs://...; echo "` would run that command, with the workflow's access to
        your project. This is called script injection. Through `env:`, the value reaches the shell as data in a
        variable, and `"$EVALUATION"` in quotes is never run as code.

        Here the value comes from your own `train` job, so the risk is small. It is large for everything in
        `github.event` that other people write: the title of a pull request, the name of a branch, a commit message.
        GitHub's [security guide](https://docs.github.com/en/actions/reference/security/secure-use) recommends using
        `env:` for all of them. If you do it every time, you never have to decide which values are safe. A trigger that
        carries no input, like a push of `raw.dvc`, helps as well: there is nothing for an attacker to fill in.

9. What does `concurrency` do here, and what would go wrong without it? You push a new `raw.dvc` twice, a minute
    apart, and a third time while the first run is still going: which runs train, and on what?

    ??? success "Solution"

        All runs of the workflow share the group `loop`, so at most one runs at a time; the others wait. Without it, two
        runs could overlap: both run the pipeline, and both train on `rps-processed:latest`, which by then is the output
        of whichever pipeline finished last. A run could evaluate and promote a candidate trained on data other than
        what its own pipeline built, and two `promote` jobs could race for the `production` alias and the Cloud Run
        revision. `cancel-in-progress: false` lets a running loop finish instead of killing it halfway through a deploy.

        GitHub keeps at most one run *waiting* in a group (unless you set `queue: max`): when the third push arrives,
        the waiting second run is cancelled and the third waits instead. Nothing is lost, because the pipeline always
        rebuilds `processed/` from *all* of `raw/`: the third run trains on the second batch's labels as well.

10. The workflow calls `train_on_vertex.sh`, `gate.py` and `promote.py`, and the same `gcloud` and `docker`
    commands you typed. Why not write the logic into the workflow itself?

    ??? success "Solution"

        The scripts keep the loop in one place. You ran and debugged each step on your laptop, `gate.py` has tests,
        and when a job fails in Actions, you can rerun the very same command by hand to find out why. Logic written
        into YAML can only be tested by pushing and waiting half an hour, and it slowly drifts away from what you do
        by hand. The workflow only decides *when* and *in which order* things run, with which identity. It also means
        the loop isn't tied to GitHub Actions: the same scripts could be started by Eventarc and Workflows, or by
        another CI system.

11. When pandera refuses a batch, what do you see in the *Actions* tab, and how do you fix it?

    ??? success "Solution"

        The `pipeline` job is red, at the step *Run the pipeline (Cloud Run job)*. `gcloud run jobs execute --wait`
        ends with `ERROR: (gcloud.run.jobs.execute) The execution failed.` and a link to the execution in the Cloud
        console, whose logs show pandera's report: which check failed for which rows. `train`, `gate` and `promote`
        are skipped, so nothing is trained on the bad batch, and the run's summary says what to do. The fix is the
        one from the loop by hand: a reviewed `drop` or `relabel` rule in `data_rules.csv`, keyed on the image's path
        in `raw/`, then a new pipeline image and an updated job. `raw/` itself is never edited, so `raw.dvc` doesn't
        change and no run starts by itself. Once the job has the rule, run the loop again from the *Actions* tab: *Run
        workflow*.

12. The fully automatic loop deploys whatever the gate lets through, at any time of day. The gate only knows the holdout
    set: a handful of numbers. A person can look at more than that before a new model meets users: which photos it got
    wrong, whether the new batch's labels look sane, whether now is a good time to deploy. GitHub calls this an
    **environment** with **required reviewers**: a job that names the environment waits until one of the reviewers
    approves it, and the run's page shows a *Review deployments* button to them.

    The change to the workflow is one line, on the `promote` job: `environment: production`.

    ??? example "The gated workflow: `loop_workflow_gated.yaml`"

        The one line that differs from `loop_workflow_solution.yaml` is highlighted.

        ```yaml linenums="1" title="loop_workflow_gated.yaml" hl_lines="115"
        --8<-- "s8_monitoring/exercise_files/monitoring_stack/loop_workflow_gated.yaml"
        ```

    !!! note "Required reviewers and private repositories"

        On GitHub Free, Pro and Team, required reviewers only work in public repositories; in a private one they need
        GitHub Enterprise. `rps-loop` holds only code and configuration (that is what `.gitignore` was for), so you can
        make it public for this part: `gh repo edit --visibility public --accept-visibility-change-consequences`. Anyone
        can then read the code and the logs of the workflow runs, which show your project's id and bucket names, but not
        the values of the secrets. `raw.dvc` lists the names of your images, but nobody can open them without access
        to the bucket. Only people with write access can start the workflow. If you keep the repository private, you
        can't add the reviewer: read along.

    Create the environment. In `rps-loop` on GitHub: *Settings* → *Environments* → *New environment*, name it
    `production`, and *Configure environment*:

    * Tick *Required reviewers* and add yourself (and your teammates: up to 6 people or teams; one approval is
        enough).
    * Leave *Prevent self-review* off if you work alone. It stops the person who started the run from approving it,
        and every run that your push starts is started by you. In a team, turn it on: then a second person always looks.
    * Under *Deployment branches and tags*, choose *Selected branches and tags* and add `main`, so that only the
        workflow on `main` can deploy to `production`.

    Click *Save protection rules*. Then copy the gated version over your workflow, push it, and start the loop by hand
    again:

    ```bash
    cp loop_workflow_gated.yaml .github/workflows/loop.yaml
    git commit -am "Ask a human before promoting" && git push
    gh workflow run loop.yaml
    ```

    The gate will most likely keep the live model again, so the `promote` job is skipped and nobody is asked. To see
    the review, you need a run where the gate says promote: the second pass below gives you one.

13. When the `promote` job waits for you, what should you look at before you click *Approve and deploy*?

    ??? success "Solution"

        Start with the run's summary: the `gate` job shows the decision, the holdout accuracy of the candidate and the
        live model, the size of the holdout set, and a link to the W&B evaluate run. In W&B, look past the one number:
        the accuracy per class and the photos the candidate gets wrong that the live model got right. A candidate that
        gains on paper and rock but loses scissors may not be what you want. Follow the candidate's lineage to the
        `rps-processed` artifact and the batches in it, and look at a few of the new labels: a careless labelling
        session shows up here first. Check that the CGI test accuracy didn't collapse, unless you decided that it
        doesn't matter. Also check the time: nobody watches a deploy that goes out just before the weekend.

14. What does the gate cost you? Which of the two versions would you keep?

    ??? success "Solution"

        * *Latency*: the loop stops until someone approves. That can be minutes or days.
        * *Someone has to be there*: on holiday, on a weekend, or when the only reviewer is ill, nothing is
            promoted. With *Prevent self-review*, the reviewer must be someone else than the person who started it.
        * *The queue stops too*: while `promote` waits, the run holds the `loop` concurrency group, so the next
            batch waits for the review as well.
        * *Rubber-stamping*: a reviewer who approves every run without looking adds latency and no safety.

        Keep the gated version. The automatic gate compares one number on a small, fixed set of photos; the reviewer
        brings what the numbers don't show, and a team learns from every rejected candidate. As you gain trust in the
        gate and its holdout set, you can automate the cases that are clear-cut and ask a human only for the rest.

15. The environment makes the `promote` job wait. What doesn't it protect against?

    ??? success "Solution"

        The review is part of the workflow, and the workflow is a file in the repository. Someone who can push to
        `rps-loop` could change the workflow to deploy from a job without `environment: production`, and Workload
        Identity Federation would hand that job the same `loop-deployer` identity: the provider only checks the
        repository. Two changes close that gap. Move the `WANDB_API_KEY` secret from the repository into the
        `production` environment, so that only an approved job gets it (*Environment secrets* on the environment's
        page). And give promotion its own service account, which WIF only grants to jobs in the environment: the
        OIDC token of such a job carries `environment: production` as a claim, which an attribute condition or
        binding can require.

16. With the loop automated, the next pass only needs your labels. Take it once more: new photos and new labels, and
    from there the workflow runs everything else.

    Take another 15 to 30 photos of your hand, about as many per class, in places and light you haven't used yet, and
    put them in a new folder `my_photos/pass-2/`. Don't reuse photos you already sent: the same photo gives the same
    stored image, which `label_batch.py` skips: it is already in `raw/`, and adds nothing. Replay only the new
    folder to the API, which now serves the model you promoted, and look at the drift job's result on your
    dashboard after its next run:

    ```bash
    export REGION=europe-west1
    export API_URL=$(gcloud run services describe classifier-api --region=$REGION --format='value(status.url)')
    uv run python traffic.py my_photos/pass-2 --url $API_URL --malformed-every 0
    ```

    Which model version does the drift job compare the window with now, and where did its reference data come
    from? Compare the KS statistics, the PSI and the mean confidence with those of your first photos in Data
    drifting.

    ??? success "Solution"

        The window's records carry the new model version, and the drift job compares them with the reference of that
        version: `reference-features/<version>.npz` in the bucket, which the training job wrote when it trained the
        candidate, so it was there the moment the model went live. Its reference data is the candidate's training
        data: the processed train split, with your labelled photos in it.

        Not everything moves. The PSI of the predicted classes falls back towards stable: the old model put most photos
        into one class, and the new one spreads them over the three classes as the reference does. The mean confidence
        usually moves back towards that of the reference too. The KS statistics on the image features barely move: the
        reference data is still 2,370 computer-generated hands on white backgrounds and a few dozen photos, and your new
        photos still look nothing like most of it. Drift in the data layer measures how different the inputs are from
        the training data. It does not tell you whether the model copes with them. To bring it down, the training data
        itself has to look like production, which takes many more batches of photos. The model layer and the holdout
        accuracy show whether the loop worked.

17. Run the loop once more, on the gated workflow, with no new code: land the window as a new batch, label it in Label
    Studio, export the labels, and let DVC record the new version of the data. The push starts the workflow. In a new
    terminal, export the variables from exercise 4 again first.

    ```bash
    uv run python label_batch.py --window gs://$BUCKET --since <start of the replay> --until <now> \
        --batch batch-003 --data-root $DATA_ROOT
    # label the batch in Label Studio, then:
    uv run python export_labels.py --batch batch-003 --data-root $DATA_ROOT
    uv run dvc update --no-download raw.dvc
    git commit -am "Add labels for batch-003" && git push
    ```

    Why do you run `dvc update` after the export, and not already after landing the batch?

    Review the `promote` job when it waits for you, and approve it if you agree with the gate. How did the holdout
    accuracy change over the two passes? Why is the gain of the second pass smaller than that of the first?

    ??? success "Solution"

        In W&B, the evaluate runs of the two passes show the holdout accuracy of each candidate next to the live model
        it was compared with. The first pass is the big step: the live model had never seen a photo and was close to
        chance on the holdout set, and the first few dozen labelled photos take it most of the way. The second pass
        adds photos in new places and light, which helps with the cases the first batch didn't cover, but the model
        has less left to learn, and every batch weighs the same in an epoch. Whether the gate promotes at all depends
        on `MIN_GAIN`: a gain smaller than that is kept out on purpose. On 30 holdout photos, a difference of one or
        two photos is noise.

        `dvc update` records any change in `raw/`, also a batch without labels. Had you pushed after landing, the
        workflow would have started, skipped `batch-003` as a pending batch, and trained for half an hour on the same
        data as before.

        In this pass no code changed. The only commit is the new version of the data, and `git log raw.dvc` now
        shows which data started which run.

In this module, a person records the new version of the data and pushes it. That keeps the loop in git: every run starts
from a commit that says which data it is about, and no extra credential is needed. In production, the trigger often
lives where the data lands, inside Google Cloud. [Eventarc](https://docs.cloud.google.com/eventarc/docs) turns events in
your project into calls: when an object is created in the data bucket (the event
`google.cloud.storage.object.v1.finalized`), it can call a Cloud Run service or start a Workflows execution, which can
in turn run the `rps-pipeline` job and the Vertex AI job. A label snapshot written by any tool then starts the loop,
with nobody at a laptop. The cost is that the trigger fires for every object in the bucket, so the target has to pick
out `raw/labels/<batch>/labels.csv` itself, and the loop's logic moves from a workflow file you can read in your
repository into cloud resources you configure with `gcloud`. Start the loop from a `.dvc` file when it already lives in
GitHub Actions next to your code and your tests, and from Eventarc when the data is written by systems you don't control
and nobody should have to push.

The deploy in this module is an **outright revision swap**: `gcloud run deploy` starts a new revision with the
candidate model, and as soon as it is ready, it gets all the traffic. If the candidate is worse on real traffic in a
way the holdout set didn't show, every user meets it at once, and you find out from the monitoring. The optional
module [Deployment testing](deployment_testing.md) is about doing this more carefully: a shadow deployment that
runs the candidate on a copy of production traffic without answering anyone, a canary deployment that sends it a
small, growing share of traffic and rolls it back automatically when a guardrail fails, and an A/B test that
measures whether it is better for users. It also explains why scraping a Cloud Run URL with Prometheus, as your
monitoring VM does, stops being correct once two revisions share the traffic.

To apply this to your project, do these in project time, not during the module:

1. Start your project's loop when the data changes: a workflow that runs on a push that changes a `.dvc` file. Use
    `dvc add` if you change the data yourself, and `dvc import-url` if it arrives in your bucket by another route.
2. Run your data pipeline as a Cloud Run job and your training as a Vertex AI custom job from that workflow, which
    authenticates with Workload Identity Federation, with no service account keys anywhere.
3. Evaluate the candidate and the live model on a holdout set that never enters your pipeline's data, decide with a
    pure, tested gate function, and promote by moving the registry alias and deploying.
4. (Optional) Add a human approval step before promotion: a `production` environment with a required reviewer.

!!! warning "Stop what is billed"

    Nothing in this module bills while it is idle: the Cloud Run job and the Vertex AI jobs only cost while they run,
    and the bucket, the secret and the images cost cents per month. Stop the VM and let the API scale to zero, as at
    the end of [Data drifting](data_drifting.md), and stop Label Studio:

    ```bash
    export REGION=europe-west1 ZONE=europe-west1-b     # again, if you opened a new terminal
    gcloud run services update classifier-api --region=$REGION --min-instances=0
    gcloud compute instances stop monitoring-vm --zone=$ZONE
    docker stop label-studio
    ```

    `gcloud run deploy` in the `promote` job changes only the image, so the service keeps `--min-instances=0` through a
    promotion.

    When you are done with the session for good, first run the delete commands in *Stop what is billed* at the end of
    [Data drifting](data_drifting.md) (they delete the window bucket, the API, the VM and the Artifact
    Registry repository with all its images: the API, pipeline and trainer images). Then delete what this module added:

    ```bash
    export PROJECT=$(gcloud config get-value project) REGION=europe-west1
    export DEPLOYER=loop-deployer@$PROJECT.iam.gserviceaccount.com
    gcloud run jobs delete rps-pipeline --region=$REGION
    gcloud ai custom-jobs list --region=$REGION     # they stop by themselves: check that none is still running
    gcloud storage rm --recursive gs://$PROJECT-data     # raw, processed, holdout, evaluations, all versions
    gcloud secrets delete wandb-api-key
    gcloud projects remove-iam-policy-binding $PROJECT --member=serviceAccount:$DEPLOYER --role=roles/run.developer
    gcloud projects remove-iam-policy-binding $PROJECT --member=serviceAccount:$DEPLOYER --role=roles/aiplatform.user
    gcloud iam service-accounts delete $DEPLOYER
    gcloud iam service-accounts delete loop-jobs@$PROJECT.iam.gserviceaccount.com
    gcloud iam workload-identity-pools providers delete github --workload-identity-pool=github --location=global
    gcloud iam workload-identity-pools delete github --location=global
    docker rm label-studio && docker volume rm label-studio-data
    ```

    A deleted workload identity pool or provider can be restored for 30 days (`gcloud iam workload-identity-pools
    undelete`), and until then its name can't be used again: if you set WIF up again within a month, pick another name.

    If you don't want to keep `rps-loop` on GitHub, delete it with its variables and secrets under *Settings* → *Danger
    Zone* → *Delete this repository*, or with `gh repo delete` (which needs `gh auth refresh -s delete_repo` first). The
    models and datasets in W&B stay until you delete them there.
