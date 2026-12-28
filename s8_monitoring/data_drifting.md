![Logo](../figures/icons/evidentlyai.png){ align=right width="130"}
![Logo](../figures/icons/monitoring.png){ align=right width="130"}

# Data drifting

---

!!! info "Core Module"

In [System monitoring](monitoring.md) you watched the system and service layers: the API is up, it answers fast and
it rejects few requests. None of that says whether the answers are *right*. A model can answer every request in 5 ms
and still be wrong about most of them, because the photos people send no longer look like the ones it was trained on:
another camera, another room, other light. That is **data drift**, and the service layer can't see it.

The honest way to know whether the answers are right is to label some requests and measure accuracy. Labels arrive
late, though, and you will do that in Closing the loop. Until then, two **monitoring layers** need no labels at all:

* the **data** layer: do the inputs still look like the **reference data**, the data the live model was trained on?
* the **model** layer: does the model still answer the way it did on the reference data, with the same mix of classes
    and the same confidence?

In this module the API stores a **production window**: every image it answered, with a record of the answer. A
scheduled **drift job** on your monitoring VM compares that window with the reference data, and pushes the result to
Prometheus, so your Grafana dashboard gets its data and model rows.

```txt
traffic.py ──▶ /predict (API on Cloud Run) ──▶ production window (bucket: production/)
                                                       │
W&B: production alias ─▶ lineage ─▶ reference data ─▶ reference.py ─▶ bucket: reference-features/
                                                       │
                                          drift job (container on the VM, every 5 minutes)
                                                       │ push
                                  Pushgateway ◀── scrapes ── Prometheus ◀── queries ── Grafana
```

The module takes about 1.5 hours. Steps that take a while say so.

!!! tip "Learning objectives"

    The learning objectives of this module are:

    * Know what data drift is measured against, and find the reference data of the live model through its lineage
    * Be able to store a production window from an API without slowing down its answers
    * Be able to hand-roll image features, a two-sample KS test and the PSI, and choose drift thresholds by the size
        of a change and the size of the sample, not by p < 0.05 alone
    * Be able to run a drift job as a scheduled container that reads a bucket through a service account and pushes its
        result to a Pushgateway
    * Understand why drift belongs on a dashboard and not in an alert, and what mean confidence can and cannot tell you

## The production window

You keep working in the `monitoring_stack` folder from [System monitoring](monitoring.md). It already contains the
files of this module:

| File | What it is |
| --- | --- |
| `window.py` | Where the production window is stored and how it is read back: a local folder or a bucket |
| `api.py` | `TODO` 4 stores every answered request in the window. `api_solution.py` is the filled-in version. |
| `reference.py` | Finds the reference data of the live model through its lineage, and stores what the drift job needs |
| `drift.py` | The drift job, with gaps for you to fill. `drift_solution.py` is the filled-in version. |
| `drift.service`, `drift.timer` | The schedule of the drift job on the VM |
| `evidently_report.py`, `embedding_drift.py` | The two optional exercises at the end |
| `test_drift.py` | Tests for the window and the drift job |

For each answered request, the API stores two things under `production/<day>/` in one place, which one setting,
`STORAGE_URI`, chooses: a local folder on your laptop, or a bucket, `gs://<bucket>`, in the cloud.

* The **image**, as the API decoded it: upright, RGB, at most 512 pixels per side, as PNG.
* A JSON **record** with five fields: `time`, `id`, `model_version`, `predicted` and `confidence`.

The API computes no features and runs no statistics. That is the drift job's work, later and elsewhere. Serving stays
fast, and when you change the features next month, you can compute them again from the stored images.

### ❔ Exercises

1. Get the control traffic. `batch-001` holds 150 images that were held back from the same collection as the training
    images in `batch-000`, so they should look just like the reference data. It downloads in a few seconds:

    ```bash
    uvx --from huggingface_hub hf download skaftenicki/rock-paper-scissors --repo-type dataset --revision v1 \
        --local-dir data/rps --include "images/batch-001/*"
    ```

2. Read `Window.save` in `window.py`. **Why does the API store the image it decoded and not the bytes it received?
    Why does it make the id itself, instead of using the file name the client sent?**

    ??? example "The production window: `window.py`"

        ```python linenums="1" title="window.py"
        --8<-- "s8_monitoring/exercise_files/monitoring_stack/window.py"
        ```

    ??? success "Solution"

        Everything a client sends is untrusted. The uploaded bytes can contain far more than pixels: EXIF metadata
        with the GPS position of the person who took the photo, data appended after the image, or a file built to
        attack whatever opens it next. The image `decode` returned has been parsed, rotated upright and stripped of
        its metadata, and re-encoding it as PNG writes only pixels. Shrinking it to 512 pixels also caps what one
        request can cost in storage. (It still contains the photo itself, so the window holds personal data: keep the
        bucket private.)

        The id becomes an object name. A file name chosen by the client, such as `../../reference-features/x.npz`,
        could put files where they don't belong or overwrite other requests. `uuid4().hex` is 32 random hexadecimal
        characters, and `save` refuses anything that isn't letters and digits. `Storage.write` also never replaces an
        object that exists.

3. Fill in `TODO` 4 in `api.py`: build the record and store it with a FastAPI
    [background task](https://fastapi.tiangolo.com/tutorial/background-tasks/), which runs after the answer has been
    sent. **Why after, and not before the `return`?**

    ??? success "Solution"

        The window lines are highlighted.

        ```python linenums="1" title="api_solution.py" hl_lines="94-102"
        --8<-- "s8_monitoring/exercise_files/monitoring_stack/api_solution.py"
        ```

        Writing two objects to a bucket takes tens of milliseconds, several times as long as the prediction itself.
        In a background task, the client has its answer before the write starts, and a bucket that is slow or down
        never fails a request: `store_in_window` counts the failure in `window_write_errors_total` and logs it. On
        Cloud Run this needs instance-based billing, which you chose in System monitoring: with request-based
        billing, the CPU is throttled as soon as the answer has been sent, and background work crawls.

4. Start the API with a local window and replay the control traffic:

    ```bash
    mkdir -p storage
    STORAGE_URI=storage uv run uvicorn api:app --port 8000
    ```

    ```bash
    uv run python traffic.py data/rps/images/batch-001     # in a second terminal
    ls storage/production/*/ | head
    cat "$(ls storage/production/*/*.json | head -1)"
    ```

    **How many records and images are in the window, and why not one for every request that `traffic.py` sent?**

    ??? success "Solution"

        150 of each, one per answered request. `traffic.py` also sent 3 malformed requests, which got a `400` and are
        counted in `predict_errors_total`, but there is no image to store for them. A record looks like this:

        ```json
        {"time": "2026-12-21T10:15:03.123+00:00", "id": "01bc7c14001544faac504ebe0ebff286",
         "model_version": "sha-1dcf1ae5", "predicted": "rock", "confidence": 0.9731}
        ```

        The window is a sample of what the model saw, not a log of everything that happened. Errors belong to the
        service layer, which already counts them.

## Detecting drift

The drift job compares the window with the reference data in two layers.

**Data layer: image features.** An image is 12,288 numbers, far too many to compare one by one. Instead, the job
reduces every image to six numbers: the **brightness** (mean pixel value) and the **contrast** (standard deviation of
the pixels) of each colour channel. They are cheap, easy to interpret, and they move when the light, the camera or the
background changes, which is how images most often drift. They miss a lot as well: a hand held at a new angle has the
same brightness. (The optional embedding drift exercise at the end covers that.)

Each feature is compared with the **two-sample Kolmogorov-Smirnov (KS) test**. Take the empirical cumulative
distribution function (ECDF) of the feature in each sample: for every value x, the share of the sample that is at most
x. The KS statistic is the largest vertical gap between the two ECDFs: 0 when the samples are distributed alike, 1 when
they don't overlap at all. Its p-value says how likely a gap that large is when both samples come from the same
distribution.

**Model layer: the predictions.** The **population stability index (PSI)** compares the share of each predicted class
in the window, $p_i$, with the share on the reference data, $q_i$:

$$
\text{PSI} = \sum_i (p_i - q_i) \ln \frac{p_i}{q_i}
$$

By a rule of thumb from credit scoring, a PSI below 0.1 is stable, 0.1 to 0.25 is worth watching, and above 0.25
something has changed enough to act on. Next to it, the job reports the **mean confidence** of the answers.

### ❔ Exercises

1. Fill in the three gaps in `drift.py`: (a) the image features, (b) the KS statistic and (c) the PSI. Use numpy only;
    the point is to see what a library would hide. The p-value of the KS test is given (`ks_p_value`). Then change
    the import at the top of `test_drift.py` from `drift_solution` to `drift`, and run the tests:

    ```bash
    uv run pytest test_drift.py
    ```

    `test_ks_test_matches_scipy` compares your KS test with the one in scipy.

    ??? example "The drift job with gaps: `drift.py`"

        ```python linenums="1" title="drift.py"
        --8<-- "s8_monitoring/exercise_files/monitoring_stack/drift.py"
        ```

    ??? success "Solution"

        The three gaps are highlighted.

        ```python linenums="1" title="drift_solution.py" hl_lines="46 56-61 80-83"
        --8<-- "s8_monitoring/exercise_files/monitoring_stack/drift_solution.py"
        ```

        The largest gap between two step functions is always at one of the steps, so it is enough to evaluate both
        ECDFs at the values of the two samples. `np.searchsorted` on a sorted array counts, for every value, how many
        elements are at most that value (`side="right"`). In the PSI, a class that never occurs in one sample would
        divide by zero, or take the log of zero, so very small shares are replaced by `eps`.

2. Look at the job's three parts: it *reads* the window and the reference data (`read_window`, `read_reference`),
    *computes* the result (`compute_drift`) and *pushes* it (`push`). **Why keep them apart? Which part do the tests
    exercise?**

    ??? success "Solution"

        `compute_drift` takes arrays and records and returns numbers: no files, no network, no Prometheus. The
        integration test in `test_drift.py` runs the solution API in-process with the window in a temporary folder,
        posts control and brightened images and one malformed request, reads the window back and calls
        `compute_drift` on it. It needs no bucket, no W&B and no Pushgateway, and runs in seconds. Only `push` talks to
        Prometheus, so the test replaces the one function it calls. The same split lets you swap a part: read from
        another store, or send the result somewhere other than Prometheus, without touching the statistics.

3. The p-value is not enough by itself. Run your KS test on made-up brightness values: a reference of 30,000 images,
    and windows of 30 to 30,000 requests that are either unchanged or brighter by 0.01 (about 1%):

    ```bash
    uv run python - <<'EOF'
    import numpy as np
    from drift import ks_test

    rng = np.random.default_rng(0)
    for shift in (0.0, 0.01):
        for n in (30, 300, 3_000, 30_000):
            reference = rng.normal(0.80, 0.05, 30_000)  # brightness of 30,000 reference images
            window = rng.normal(0.80 + shift, 0.05, n)  # a window of n requests, brighter by `shift`
            statistic, p = ks_test(reference, window)
            print(f"shift {shift:4}  n {n:6}  KS {statistic:.3f}  p {p:.2g}")
    EOF
    ```

    **Which of the eight windows would "p < 0.05" call drift? Which would `KS_THRESHOLD` alone? Why does `drift.py`
    require both a large statistic and a small p-value? And why is `KS_ALPHA` 0.01 / 6 and not 0.01?**

    ??? success "Solution"

        ```txt
        shift  0.0  n     30  KS 0.134  p 0.63
        shift  0.0  n    300  KS 0.064  p 0.18
        shift  0.0  n   3000  KS 0.014  p 0.64
        shift  0.0  n  30000  KS 0.004  p 0.95
        shift 0.01  n     30  KS 0.294  p 0.0085
        shift 0.01  n    300  KS 0.072  p 0.088
        shift 0.01  n   3000  KS 0.078  p 6.8e-15
        shift 0.01  n  30000  KS 0.076  p 1.3e-76
        ```

        * **p < 0.05** calls the brighter window drift at 30, 3,000 and 30,000 requests. The size of the change is
            the same each time (a KS statistic of about 0.08), but the more requests, the more certain the test is
            that it is not zero, so the p-value drops towards nothing. With a busy service, p < 0.05 alarms on every
            change, however small. A 1% change in brightness is rarely worth anyone's time.
        * **`KS_THRESHOLD` (0.15) alone** calls only the window of 30 brighter requests drift, with a statistic of
            0.29. That is mostly chance: with 30 requests, unchanged windows reach 0.13 as well, and the true change is
            0.08. Small windows have noisy statistics.
        * **Both together** ask two questions: is the change large enough to care about (the statistic), and is it
            unlikely to be chance (the p-value)? None of these eight windows passes both, which is right: the true
            change is too small to matter. The threshold has to be chosen for your data and your number of requests.
            We chose 0.15 for windows of about 150 requests: when we drew 150 random images from the reference data
            300 times, the largest of the six statistics was above 0.15 only once. With tens of thousands of requests
            a window, you could go lower.
        * **Multiple testing:** the job runs six tests on every window. If each has a 1% chance of a false alarm, the
            chance that at least one of six does is up to 1 − 0.99⁶ ≈ 6%, and with p < 0.05 up to 26%. Dividing the
            1% by the number of tests (the Bonferroni correction) keeps the chance of any false alarm in a run at about
            1%. On a schedule, there are many runs a day, so even that adds up: another reason not to page anyone on
            drift.

## The reference data, through lineage

Drift is always drift *from* something. That something is the **reference data**: the data the live model was
trained on. Not last week's traffic, and not the test set, but what this model learned "normal" from. When the live
model changes, its reference data changes with it.

Which data is that? You can't tell from the model file. It has to be recorded when the model is trained, as
**lineage**: in W&B, the training run *uses* a dataset artifact and *logs* a model artifact, and the
[registry](../s3_reproducibility/logging.md) points the alias `production` at the model that is live. From the alias
you can follow the graph back: the model, the run that logged it, and the dataset that run used. In your project, that
dataset is the versioned output of your [Data foundations](../s4_data_foundations/README.md) pipeline. Here,
`train.py --wandb` records the same chain for the model you serve.

### ❔ Exercises

1. Train again, this time with the lineage recorded in W&B. If you set up your own environment in System monitoring, add
    W&B first (`uv add wandb`). You need to be logged in (`uv run wandb login`). The run goes to your default entity,
    your username or a team; set `WANDB_ENTITY` to log it somewhere else. It can't be the name of your organization: W&B
    refuses runs logged directly to an organization. If linking to the registry fails from your personal entity, use a
    team entity (see [Logging](../s3_reproducibility/logging.md)). This takes as long as before, plus a few seconds to
    upload about 30 MB:

    ```bash
    uv run python train.py --wandb
    ```

    Restart the API so that it serves the checkpoint you just logged: ++ctrl+c++ in its terminal, then the same command
    as before. Training is seeded, so on the same machine you often get the same model version as before; on another
    machine the version can change. In W&B, open the [Registry](https://wandb.ai/registry), then *Model* →
    `rps-classifier`, the version with the alias `production`, and its lineage. **What does the graph show? Which
    question about the model can you answer from it that you couldn't answer from the checkpoint file?**

    ??? success "Solution"

        Three nodes and two edges: the dataset `rps-training-data` → the training run → the model `rps-classifier`,
        linked into the registry with the alias `production`. From the graph you can say which data the live model was
        trained on, exactly (the dataset version has a content digest), and which run, with which code and settings,
        produced it. The checkpoint only holds weights.

        The training data is stored the way the model sees it: 2,370 images of 64 x 64 pixels in `train.pt`, the same
        form as the training split of the Data foundations pipeline.

2. Find the reference data of the live model, and store what the drift job needs to know about it next to the window
    (about 30 seconds):

    ```bash
    uv run python reference.py --storage storage
    ```

    **What does `reference.py` store, and why not simply the reference images?**

    ??? example "Finding the reference data: `reference.py`"

        ```python linenums="1" title="reference.py"
        --8<-- "s8_monitoring/exercise_files/monitoring_stack/reference.py"
        ```

    ??? success "Solution"

        For every reference image: its six image features, the class the live model predicts for it, and the
        confidence. It stores them in `storage/reference-features/<model version>.npz`, about 100 kB. The drift job
        runs every few minutes, and the reference data only changes when the live model does, so it would be wasteful
        to download 30 MB of images and run the model over them every time. It also means the drift job on the VM
        needs no W&B login: it only reads the bucket. The price is that you must run `reference.py` again when the
        alias moves to another model, or when you change the features. The drift job tells you if you forgot: it finds
        no reference for the model version in the window. `reference.py` computes the features with `image_features`
        from your `drift.py`, so the reference and the window are described by the same function.

## Control and drift traffic

Now the drift job gets something to compare. **Control traffic** looks like the reference data and should not alarm:
`batch-001`. **Drift traffic** doesn't: first the RPS test set, then photos of your own hand.

### ❔ Exercises

1. Replay the control traffic again: the API now serves the model you just trained, and the drift job compares one
    model version at a time, the one that answered the latest request. Then run the job. `--minutes 1` limits the
    window to the last minute:

    ```bash
    uv run python traffic.py data/rps/images/batch-001
    uv run python drift.py --storage storage --minutes 1
    ```

    **Does any feature drift? What are the PSI and the mean confidence?**

    ??? success "Solution"

        Nothing drifts. With the model we trained (93.3% on the test set) we got:

        ```txt
        last 1 minutes: 150 requests, 150 answered by model version sha-1dcf1ae5
        feature            KS   p-value
        brightness_r    0.101      0.11
        brightness_g    0.103     0.097
        brightness_b    0.092      0.17
        contrast_r      0.074      0.41
        contrast_g      0.095      0.15
        contrast_b      0.099      0.12
        PSI of the predicted classes: 0.000 (stable)
        mean confidence: 0.871 (reference 0.879)
        ```

        Your model gives slightly different numbers. The KS statistics are around 0.1, which is how large they get by
        chance alone with 150 requests (exercise 3 of [Detecting drift](#detecting-drift)), and the p-values say so.

2. Now wait a minute, replay the test set, and run the job again:

    ```bash
    uv run python traffic.py data/rps/test
    uv run python drift.py --storage storage --minutes 1
    ```

    **Which features drift? Did the PSI or the mean confidence move? The model is about 93% accurate on exactly these
    images: is this drift a problem?**

    ??? success "Solution"

        All six features drift, with KS statistics from 0.39 to 0.62 and p-values below 1e-40. The test set was
        rendered separately from the training images, with brighter backgrounds and less contrast: its mean
        `brightness_r` is 0.905 against 0.849, its mean `contrast_r` 0.140 against 0.221. The PSI stays stable (0.02)
        and the mean confidence drops only a little (0.845 against 0.879).

        And the model is still 93% accurate. The inputs changed in a way the model doesn't care about: the
        augmentation during training (random colour changes) taught it to ignore brightness and contrast, more or
        less. That is the most important thing to know about drift: **drift is a change in the data, not a failure of
        the model.** It is a reason to look, not proof that something is broken. It is also why the test set is no
        good as control traffic for this check.

3. Now the real thing. Take at least 30 photos of your own hand with your phone, about 10 each of rock, paper and
    scissors, in different places and light. Copy them into a folder `my_photos/` in `monitoring_stack`, replay them,
    and run the job. The API accepts JPEG and PNG and applies the rotation stored in the photo. iPhones save HEIC by
    default: choose *Most Compatible* under *Settings* → *Camera* → *Formats*, or convert the photos to JPEG first.

    ```bash
    uv run python traffic.py my_photos --malformed-every 0
    uv run python drift.py --storage storage --minutes 1
    ```

    Then open a few of the images under `storage/production/` and their records. **What drifts now? What happens to
    the PSI and the mean confidence? Is the model right about your photos?**

    ??? success "Solution"

        Expect most or all features to drift, by more than the test set did. Real photos are nothing like the
        computer-generated hands on white backgrounds that the model was trained on: darker, busier backgrounds, and
        other skin tones and light. The PSI usually moves into *watch* or *act*, because the model piles most photos
        into one or two classes, and the mean confidence often drops. Look at the photos and the records: many
        answers are wrong. The confidence may still be high for some of them, which is what makes it a weak signal
        on its own (see [What drift can and cannot tell you](#what-drift-can-and-cannot-tell-you)).

        These photos stay in your window, which is the point: in Closing the loop you label them and train on them.
        `storage/` is ignored by git, so they don't end up in your repository by accident.

## Drift on the dashboard

Prometheus pulls: it scrapes a target that is always there. The drift job is the opposite: it starts, works for a few
seconds and exits, so there is nothing left to scrape. The **Pushgateway** fills that gap. A batch job *pushes* its
result to it, the Pushgateway keeps the last value of each metric, and Prometheus scrapes the Pushgateway. This is
what it is meant for: the [Prometheus documentation](https://prometheus.io/docs/practices/pushing/) recommends it only
for the outcome of batch jobs, not for anything a long-running service can expose itself.

The flip side is that the Pushgateway never forgets. If a job stops running, its last numbers stay there, looking
current. That is why `push` replaces everything the job pushed before, and pushes only the window size when there were
too few requests to judge, and why it pushes `drift_last_success_timestamp_seconds`: `time() -
drift_last_success_timestamp_seconds` tells you how old the numbers are.

The drift job runs from the API's image, with another command: the same code and the same package versions compute
the features of the window as computed those of the reference data. In `compose.yaml`, the `drift` service has a
profile, so `docker compose up` doesn't start it; `docker compose run --rm drift` runs it once.

### ❔ Exercises

1. Stop the `uvicorn` from before (++ctrl+c++). Make sure `api.py` has `TODO` 4 filled in, then rebuild and start the
    stack. The rebuild takes seconds, because only the code changed. Then replay the control traffic, and run the drift
    job once in a container (pulling the Pushgateway image takes a few seconds):

    ```bash
    docker compose up -d --build
    uv run python traffic.py data/rps/images/batch-001
    docker compose run --rm drift
    ```

    The API in the container writes the window to `./storage`, the same folder as before. On Linux, the files it
    writes may belong to root, because the container runs as root; delete them with `sudo rm -r storage/production`
    if you need to.

    Open the Pushgateway at <http://localhost:9091>, and query `drift_ks_statistic` in Prometheus at
    <http://localhost:9090>. Then run the job once more after 10 minutes without traffic (`docker compose run --rm
    drift`), or right away on an empty window with `docker compose run --rm drift python drift.py --minutes 0.05`.
    **What does the Pushgateway show after each run? What would go wrong if the job only ever pushed the drift
    numbers?**

    ??? example "The stack: `compose.yaml` and `prometheus.yml`"

        ```yaml linenums="1" title="compose.yaml"
        --8<-- "s8_monitoring/exercise_files/monitoring_stack/compose.yaml"
        ```

        ```yaml linenums="1" title="prometheus.yml"
        --8<-- "s8_monitoring/exercise_files/monitoring_stack/prometheus.yml"
        ```

    ??? success "Solution"

        After the first run, the group `job="drift"` holds the six KS statistics and p-values, the PSI, the mean
        confidence of the window and of the reference data, the window size and the time of the run. After the run on
        an empty window, only `drift_window_size` (0) and the time are left: every push replaces the group. If the job
        only pushed when it had a result, an hour without traffic would leave the last drift numbers on the dashboard,
        looking as if they had just been measured. In Prometheus, the series carry the label `job="drift"`, not
        `job="pushgateway"`, because the scrape job sets `honor_labels: true`.

2. Fill in the data and model rows of your Grafana dashboard (<http://localhost:3000>), which were placeholders until
    now. Use the queries below; add the thresholds as dashed lines (*Thresholds* → *Show thresholds* → *As lines
    (dashed)*). Then export the dashboard over `grafana/dashboards/monitoring.json`, as in System monitoring.

    | Row | Panel | Query |
    | --- | --- | --- |
    | Data | KS statistic per feature, threshold 0.15 | `drift_ks_statistic{job="drift"}` |
    | Data | KS p-value per feature, log scale, threshold 0.0017 | `drift_ks_pvalue{job="drift"}` |
    | Data | Requests in the drift window | `drift_window_size{job="drift"}` |
    | Model | PSI, thresholds 0.1 and 0.25 | `drift_psi{job="drift"}` |
    | Model | Mean confidence, window and reference | `drift_mean_confidence{job="drift"}` |

    Replay the test set, run the job, and watch the dashboard. **Why do the drift panels move in steps, while the
    service panels move all the time? Which panels go empty when the window has too few requests?**

    ??? success "Solution"

        The service metrics are counted on every request and scraped every few seconds. The drift numbers change only
        when the job runs and pushes a new result; in between, Prometheus scrapes the same value from the Pushgateway
        again and again. With too few requests, the KS, PSI and confidence panels show no data, and only the window
        size remains: there is nothing to judge, and the dashboard says so instead of showing stale numbers.

        The solution dashboard of [System monitoring](monitoring.md) (`grafana/dashboard_solution.json`) has these
        panels, plus a *Share of predicted classes* panel computed live from the request counter.

## Running it in the cloud

In the cloud, the API on Cloud Run writes the window to a bucket, and the drift job runs on your monitoring VM every
5 minutes, started by a systemd timer, the scheduler built into the VM's Linux. (Cron would work as well; a timer
writes each run's output to the journal and never starts a run while the last one is still busy.) Both reach the
bucket through their **service accounts**, the identities Google Cloud gives to services and VMs: no key file is
created or copied anywhere. Each gets its own service account, with only the access it needs:

| Who | Service account | Role | What it allows |
| --- | --- | --- | --- |
| The API on Cloud Run | `classifier-api` | `roles/storage.objectCreator` on the bucket | Create objects; not read, list, replace or delete them |
| The drift job on the VM | `monitoring-vm` | `roles/storage.objectViewer` on the bucket | Read and list objects |
| The VM, to pull the image | `monitoring-vm` | `roles/artifactregistry.reader` on the repository | Pull images |

!!! warning "This part costs money"

    The bucket costs cents. The VM and the Cloud Run service from System monitoring are what you pay for; Closing the
    loop reuses all three, so keep them until the end of the day, but stop them as described in
    [Stop what is billed](#stop-what-is-billed) when you are done.

### ❔ Exercises

1. Create the bucket and the two service accounts, and give each its roles (about a minute). Bucket names are
    global, so `$PROJECT-monitoring` is used to make yours unique:

    ```bash
    export PROJECT=$(gcloud config get-value project) REGION=europe-west1 ZONE=europe-west1-b
    export BUCKET=$PROJECT-monitoring
    gcloud services enable iam.googleapis.com storage.googleapis.com
    gcloud storage buckets create gs://$BUCKET --location=$REGION \
        --uniform-bucket-level-access --public-access-prevention
    gcloud iam service-accounts create classifier-api --display-name="Classifier API"
    gcloud iam service-accounts create monitoring-vm --display-name="Monitoring VM"
    gcloud storage buckets add-iam-policy-binding gs://$BUCKET --role=roles/storage.objectCreator \
        --member=serviceAccount:classifier-api@$PROJECT.iam.gserviceaccount.com
    gcloud storage buckets add-iam-policy-binding gs://$BUCKET --role=roles/storage.objectViewer \
        --member=serviceAccount:monitoring-vm@$PROJECT.iam.gserviceaccount.com
    gcloud artifacts repositories add-iam-policy-binding monitoring --location=$REGION \
        --role=roles/artifactregistry.reader --member=serviceAccount:monitoring-vm@$PROJECT.iam.gserviceaccount.com
    ```

    If a binding fails because the service account does not exist yet, wait a few seconds and run it again: a new
    service account takes a moment to become visible.

2. Store the reference features in the bucket. `reference.py` runs on your laptop and writes with your own Google
    login; if you haven't set that up for code in [Using the cloud](../s6_the_cloud/using_the_cloud.md), do it first:

    ```bash
    gcloud auth application-default login     # only if you haven't before
    uv run python reference.py --storage gs://$BUCKET
    ```

3. Build and push the new image, and deploy it with the bucket and its service account (a few minutes: the upload
    only contains the layers that changed):

    ```bash
    export IMAGE=$REGION-docker.pkg.dev/$PROJECT/monitoring/classifier-api:v2
    docker build --platform linux/amd64 -f api.dockerfile -t $IMAGE .
    docker push $IMAGE
    gcloud run deploy classifier-api --image=$IMAGE --region=$REGION \
        --min-instances=1 --max-instances=1 --no-cpu-throttling --memory=1Gi --allow-unauthenticated \
        --service-account=classifier-api@$PROJECT.iam.gserviceaccount.com --set-env-vars=STORAGE_URI=gs://$BUCKET
    export API_URL=$(gcloud run services describe classifier-api --region=$REGION --format='value(status.url)')
    uv run python traffic.py data/rps/images/batch-001 --url $API_URL
    gcloud storage ls gs://$BUCKET/production/
    curl -s $API_URL/metrics | grep window_write_errors_total
    ```

    **The API's service account can create objects in the bucket but not read them. Why is that a good idea?**

    ??? success "Solution"

        The API is the part on the internet. If someone found a way to make it do things it shouldn't, a write-only
        identity can't be used to read the photos other people sent, list them, or delete the window. The drift job,
        which needs to read, runs on the VM, which has no open ports. `window_write_errors_total` should be 0; if it
        grows, the API's log (*Logs* tab of the service) says why, usually a missing role.

4. Give the VM its own service account. The VM has to be stopped for that, which takes about a minute:

    ```bash
    gcloud compute instances stop monitoring-vm --zone=$ZONE
    gcloud compute instances set-service-account monitoring-vm --zone=$ZONE \
        --service-account=monitoring-vm@$PROJECT.iam.gserviceaccount.com --scopes=cloud-platform
    gcloud compute instances start monitoring-vm --zone=$ZONE
    ```

    `--scopes=cloud-platform` lets the VM ask for any Google API; what it may actually do is decided by the roles
    above. SSH takes about half a minute longer than `start` to come up: if the next `scp` fails with return code
    255, wait a moment and run it again.

5. Prepare the files for the VM on your laptop. Your `prometheus.cloud.yml` from System monitoring needs the
    Pushgateway job: copy the last block of the course's file below into yours, below the `api` job. Then write the
    VM's settings into a file, `vm.env`, and copy everything to the VM:

    ```yaml linenums="1" title="prometheus.cloud.yml"
    --8<-- "s8_monitoring/exercise_files/monitoring_stack/prometheus.cloud.yml"
    ```

    ```bash
    cat > vm.env <<EOF
    PROMETHEUS_CONFIG=./prometheus.cloud.yml
    STORAGE_URI=gs://$BUCKET
    DRIFT_IMAGE=$IMAGE
    EOF
    gcloud compute scp --zone=$ZONE --recurse compose.yaml prometheus.cloud.yml grafana drift.service drift.timer \
        monitoring-vm:~/monitoring_stack/
    gcloud compute scp --zone=$ZONE vm.env monitoring-vm:~/monitoring_stack/.env
    ```

    Compose reads `.env` in the project folder by itself, so on the VM `docker compose` now knows which Prometheus
    configuration, bucket and image to use. If you exported your dashboard with the drift panels, it is in
    `grafana/dashboards/` and goes along.

6. Log in to the VM, start the Pushgateway, restart Prometheus with the new configuration, and run the drift job once
    by hand. The first run pulls the image (about 1.4 GB, a minute or two). Docker on the VM logs in to Artifact
    Registry with a short-lived token of the VM's service account:

    ```bash
    gcloud compute ssh monitoring-vm --zone=$ZONE
    cd ~/monitoring_stack
    docker compose up -d prometheus grafana pushgateway
    docker compose restart prometheus
    gcloud auth print-access-token | docker login -u oauth2accesstoken --password-stdin https://europe-west1-docker.pkg.dev
    docker compose run --rm drift
    ```

    (Use the region of your repository in the `docker login` line.) The job should report the 150 control requests
    you replayed in exercise 3, if that was less than 10 minutes ago, or too few requests otherwise. Then install the
    timer, still on the VM, and check when it runs next:

    ```bash
    sed "s/YOUR_USER/$USER/g" drift.service | sudo tee /etc/systemd/system/drift.service
    sudo cp drift.timer /etc/systemd/system/
    sudo systemctl daemon-reload
    sudo systemctl enable --now drift.timer
    systemctl list-timers drift.timer
    ```

    ??? example "The schedule: `drift.service` and `drift.timer`"

        ```ini linenums="1" title="drift.service"
        --8<-- "s8_monitoring/exercise_files/monitoring_stack/drift.service"
        ```

        ```ini linenums="1" title="drift.timer"
        --8<-- "s8_monitoring/exercise_files/monitoring_stack/drift.timer"
        ```

    Leave the VM (`exit`).

7. Open the SSH tunnel again, now with the Pushgateway's port too, and keep it running:

    ```bash
    gcloud compute ssh monitoring-vm --zone=$ZONE -- -N -L 3000:localhost:3000 -L 9090:localhost:9090 \
        -L 9091:localhost:9091
    ```

    In a **second terminal** on your laptop, in the same folder, set the variables again and replay first the control
    traffic and, at least 10 minutes later, your photos:

    ```bash
    export REGION=europe-west1 ZONE=europe-west1-b
    export API_URL=$(gcloud run services describe classifier-api --region=$REGION --format='value(status.url)')
    uv run python traffic.py data/rps/images/batch-001 --url $API_URL
    uv run python traffic.py my_photos --url $API_URL --malformed-every 0     # 10 minutes later
    ```

    Watch your dashboard at <http://localhost:3000> and the job's log on the VM (`gcloud compute ssh monitoring-vm
    --zone=$ZONE --command "journalctl -u drift.service -n 30"`). **How long does it take from the replay until the
    dashboard shows it? Which layer notices your photos: system, service, data or model? Who can see the window and
    the drift numbers?**

    ??? success "Solution"

        Up to 5 minutes until the next run of the timer, plus up to 15 seconds until Prometheus scrapes the
        Pushgateway. Each request stays in the 10-minute window for two runs. Your photos show up in the data layer
        (the KS statistics) and the model layer (the PSI and usually the confidence). The system and service layers
        don't notice anything: the API answered every photo, fast and without errors. That is the whole reason for
        this module.

        The window is in a bucket without public access, readable by the VM's service account and by members of your
        project. The drift numbers are on the Pushgateway, which listens on the VM's `127.0.0.1` only, like Prometheus
        and Grafana. What is public is the API's `/metrics`, as before, which now also shows
        `window_write_errors_total`, and `/predict`, through which anyone can add images to your window. A real service
        would require authentication on both.

## What drift can and cannot tell you

**Drift goes on the dashboard, not in an alert.** In System monitoring you set an alert on the share of failing
requests, because that is a symptom users feel, now. Drift is different. As the test set showed, inputs can drift
while the model stays accurate, and when drift does matter, the response is to look at the data, collect labels and
retrain: days of work, not a fix at 3 a.m. Put drift where people look during the working day, and decide in advance
who looks at it and what they do when it moves.

**Mean confidence is a label-free signal, and a weak one.** When the inputs move away from the training data, the
model often becomes less sure, and the mean confidence drops before any label arrives. It works only as far as the
model's confidence means something: neural networks are often confidently wrong on inputs unlike anything they saw in
training, and then the confidence stays high while the accuracy falls. The idea can be taken further: if a model is
*calibrated*, so that answers given with 80% confidence are right 80% of the time, the mean confidence estimates the
accuracy itself. NannyML's confidence-based performance estimation (CBPE) is built on this idea, and it stands or
falls with the calibration.

**Which tools?** The statistics in this module are the same ones the libraries use, which is why you wrote them
yourself. Of the open-source drift libraries, Evidently is the one still actively maintained, and you can try it
below. We don't teach NannyML or WhyLabs: WhyLabs has shut down (its platform was open-sourced), and NannyML has had no
release since it was acquired in 2025. The managed services, such as Vertex AI Model Monitoring and SageMaker Model
Monitor, compute similar statistics for models served on their own platforms.

## Optional: a second opinion with Evidently

[Evidently](https://www.evidentlyai.com/) is an open-source library that runs many drift tests at once and writes an
HTML report. Its API has changed a lot between versions (0.7.0 broke most code written for 0.6), so the course pins it
in `pyproject.toml` to the exact version the script is written for, 0.7.23. If you set up your own environment in
System monitoring, add it with the same pin: `uv add evidently==0.7.23`.

### ❔ Exercises

1. Run Evidently on the same windows as your drift job: replay the control traffic, run the report, then the same for
    the test set. Each run takes about 10 seconds, most of it to import Evidently. Open the HTML files in a browser.

    ```bash
    uv run python traffic.py data/rps/images/batch-001
    uv run python evidently_report.py --storage storage --minutes 1 --out control.html
    ```

    **Which test and which threshold does Evidently use for the image features, and which for the predicted class?
    Does it agree with your drift job on the control traffic? Why or why not?**

    ??? example "The report: `evidently_report.py`"

        ```python linenums="1" title="evidently_report.py"
        --8<-- "s8_monitoring/exercise_files/monitoring_stack/evidently_report.py"
        ```

    ??? success "Solution"

        With more than 1,000 reference rows, Evidently uses the **normalised Wasserstein distance** for numerical
        columns (how far the distribution moved, in units of the reference's standard deviation) and the
        **Jensen-Shannon distance** for categorical ones, each with a threshold of 0.1. With 1,000 rows or fewer it
        would use KS and chi-squared instead. The whole dataset counts as drifted when at least half of the columns
        drift.

        On the test set, both agree: everything drifts except the predicted class. On the control traffic they
        disagree. We got Wasserstein distances of 0.12 to 0.15 on all six features, so Evidently reported six of seven
        columns as drifted, while our KS tests said nothing changed. Both are right about different things: batch-001
        is very slightly brighter than batch-000 (mean brightness 0.858 against 0.849), about a seventh of a standard
        deviation. Evidently's threshold asks only "did it move by a tenth of a standard deviation?", whatever the
        number of requests, and doesn't ask whether 150 requests can show that reliably. Neither tool knows whether
        the change matters: the model's confidence (0.871 against 0.879) says it doesn't. Defaults are choices; write
        down yours, with the reason.

## Optional: embedding drift

Brightness and contrast are features we chose, and they can miss changes the model cares about, as well as flag
changes it ignores, as the test set showed. The model has its own description of every image: the 128 numbers its
penultimate layer passes to the last one, the **embedding**. Comparing the embeddings of the window with those of the
reference data asks whether the inputs changed *as the model sees them*. For images, this is what current research
recommends.

A KS test compares one number at a time; embeddings have 128. The **maximum mean discrepancy (MMD)** compares whole
distributions of vectors through a kernel $k$, a similarity between two points:

$$
\text{MMD}^2 = \overline{k(x, x')} + \overline{k(y, y')} - 2\,\overline{k(x, y)}
$$

the mean similarity within the reference sample $x$, plus that within the window $y$, minus twice that across them.
It is about 0 when both come from the same distribution. Whether it is larger than chance is found by a **permutation
test**: shuffle which points belong to which sample many times, and see how often the shuffled MMD² is as large as
the real one.

### ❔ Exercises

1. Before you open the solution, write the two functions yourself: `mmd2`, and `mmd_test` with a Gaussian kernel
    $k(a, b) = e^{-\lVert a - b \rVert^2 / \sigma^2}$ whose width $\sigma^2$ is the median squared distance between the
    points. The embeddings are the input of the model's last layer, `fc1`, which a
    [forward hook](https://docs.pytorch.org/docs/stable/generated/torch.nn.Module.html#torch.nn.Module.register_forward_hook)
    catches. Then run `embedding_drift.py` (yours or ours) on the control traffic and on the test set, replayed as in
    [Control and drift traffic](#control-and-drift-traffic). Each run takes about 15 seconds:

    ```bash
    uv run python embedding_drift.py --storage storage --minutes 1
    ```

    **Does embedding drift agree with the image features on the control traffic and the test set? What would you
    expect for your phone photos?**

    ??? success "Solution"

        ```python linenums="1" title="embedding_drift.py"
        --8<-- "s8_monitoring/exercise_files/monitoring_stack/embedding_drift.py"
        ```

        We got MMD² 0.002 with a p-value of 0.94 for the control traffic, and MMD² 0.09 with a p-value of 0.005 for
        the test set. With 200 permutations, 0.005 (1/201) is the smallest p-value the test can give: none of the
        shuffles came close. So the embeddings agree with the image features here: the test set looks different to
        the model too, even though the model still classifies it well. Your phone photos should be far from the
        reference data in embedding space. Embeddings catch changes in shape and content that brightness and contrast
        can't see, but they are harder to explain: they say *that* the inputs changed for the model, not *how*.

## Apply it to your project

Do these in project time, not during the module:

1. Store a production window from your project's API in a bucket, written with a service account that can only create
    objects.
2. Find your live model's reference data through its lineage: the `production` alias, the run that logged the model,
    and the versioned output of your Data foundations pipeline that the run used.
3. Run a scheduled drift check that reports to your monitoring stack, with thresholds you can explain, and show it on
    your dashboard next to the service panels.

## Stop what is billed

Closing the loop reuses the bucket, the window in it, the VM and the service. When you are done for the day, stop the
VM and let the API scale to zero, as in [System monitoring](monitoring.md#stop-what-is-billed); the timer starts again
with the VM. The bucket costs cents per month and can stay.

```bash
export REGION=europe-west1 ZONE=europe-west1-b     # again, if you opened a new terminal
gcloud run services update classifier-api --region=$REGION --min-instances=0
gcloud compute instances stop monitoring-vm --zone=$ZONE
```

When you are done with the session for good, delete everything both modules created:

```bash
export PROJECT=$(gcloud config get-value project) BUCKET=$(gcloud config get-value project)-monitoring
gcloud run services delete classifier-api --region=$REGION
gcloud compute instances delete monitoring-vm --zone=$ZONE
gcloud storage rm --recursive gs://$BUCKET
gcloud iam service-accounts delete classifier-api@$PROJECT.iam.gserviceaccount.com
gcloud iam service-accounts delete monitoring-vm@$PROJECT.iam.gserviceaccount.com
gcloud artifacts repositories delete monitoring --location=$REGION
```
