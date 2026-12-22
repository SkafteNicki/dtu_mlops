![Logo](../figures/icons/prometheus.png){ align=right width="130"}
![Logo](../figures/icons/monitoring.png){ align=right width="130"}

# System monitoring

---

!!! info "Core Module"

A model that passed every test on your laptop can still fail in production: the container runs out of memory, a client
starts sending broken requests, answers get slow, or the images people send stop looking like the ones the model was
trained on. Monitoring is how you find out before your users tell you. We look at a deployed model at four
**monitoring layers**:

| Layer | The question it answers | Example signal |
| --- | --- | --- |
| **System** | Is the machine and the process healthy? | Is the target up, memory, CPU |
| **Service** | Are requests answered, how fast, and how often do they fail? | Request rate, p95 latency, error rate |
| **Data** | Does the input still look like what the model was trained on? | Drift of image features against the **reference data** |
| **Model** | Are the predictions still good? | Share of each predicted class, mean confidence, accuracy once labels arrive |

This session has three modules. In this one, **System monitoring**, you cover the system and service layers: you
instrument an image classifier API with Prometheus metrics, look at it in Grafana, move the whole thing to the cloud and
make an alert reach your phone. In [Data drifting](data_drifting.md) you store a **production window** and fill in the
data and model layers. In [Closing the loop](closing_the_loop.md), newly labelled data flows back into training and a
better model gets deployed.

```txt
traffic.py ──▶ /predict  (FastAPI API, on Cloud Run) ◀── scrapes /metrics ── Prometheus ◀── queries ── Grafana ──▶ Discord
                                                                             └────── always-on VM ──────┘    (alert)
```

The module takes about 2.5 hours. Steps that take a while say so, so you can plan around them.

!!! tip "Learning objectives"

    The learning objectives of this module are:

    * Know the four monitoring layers and which signals belong to each
    * Be able to instrument a Python API with Prometheus counters and histograms, and read the result with PromQL
    * Be able to run Prometheus and Grafana with docker compose, with the Grafana data source and dashboard provisioned
        from files
    * Understand why scraping a serverless service only works while it runs one instance, and what production systems
        do instead
    * Be able to run a monitoring stack on a VM you sized yourself, with no monitoring ports open to the
        internet, and send an alert to a channel

## The API we monitor

Everything in this module happens in one self-contained folder:
[`s8_monitoring/exercise_files/monitoring_stack`](https://github.com/SkafteNicki/dtu_mlops/tree/main/s8_monitoring/exercise_files/monitoring_stack).
It holds a small FastAPI app, much like the one you built in [Requests and APIs](../s7_deployment/apis.md), that
serves the Rock-Paper-Scissors (RPS) model you have trained since the
[Deep Learning Software](../s1_development_environment/deep_learning_software.md) final exercise. You do not need your
own project's API to be finished: you monitor this one first, and apply the same ideas to your project afterwards. The
files are:

| File | What it is |
| --- | --- |
| `dataset.py` | Everything specific to the dataset: the class names, the image size, the preprocessing and how to load the data |
| `model.py` | The same small CNN as in [Code structure](../s2_organisation_and_version_control/code_structure.md), and how its checkpoint is loaded |
| `train.py` | Trains the CNN on `batch-000` with the same setup as there, and saves `models/model.pth` |
| `api.py` | The API, with gaps for you to fill. `api_solution.py` is the filled-in version. |
| `traffic.py` | Replays a folder of images through the API, with a few malformed requests mixed in |
| `api.dockerfile`, `compose.yaml` | The API as a container, and the local stack: API, Prometheus and Grafana |
| `prometheus.yml`, `prometheus.cloud.yml`, `grafana/` | Configuration for Prometheus and Grafana |
| `test_api.py` | Tests for the solution API |
| `window.py`, `drift.py`, `reference.py` and the rest | The production window and the drift job of [Data drifting](data_drifting.md) |

### ❔ Exercises

1. Copy the folder somewhere you can work in it, and set up an environment for it. If you work inside a clone of the
    course repository, `uv sync --group exercises` already gives you everything. Otherwise:

    ```bash
    cp -r dtu_mlops/s8_monitoring/exercise_files/monitoring_stack ~/monitoring_stack
    cd ~/monitoring_stack
    uv init --bare
    uv add -r requirements.txt torch torchvision requests
    uv add --dev pytest httpx
    ```

    On Linux this installs torch with the CUDA libraries, which takes several GB. See
    [the note on installing PyTorch](../s1_development_environment/deep_learning_software.md#a-note-on-installing-pytorch)
    if you want the much smaller CPU-only build instead.

2. Get the data and a model. If you still have `data/rps` from the
    [Deep Learning Software](../s1_development_environment/deep_learning_software.md) final exercise, copy it into the
    folder; otherwise download it again from the course's copy on the Hugging Face Hub (about 5 minutes, many small
    files):

    ```bash
    uvx --from huggingface_hub hf download skaftenicki/rock-paper-scissors --repo-type dataset --revision v1 \
        --local-dir data/rps --include "images/batch-000/*" --include "labels/batch-000/*" --include "test/*"
    ```

    This gives you `data/rps/images/batch-000/` with its labels in `data/rps/labels/batch-000/labels.csv` (2,370
    training images) and `data/rps/test/` (372 test images, one folder per class). Then train the model, with the same
    setup as in [Code structure](../s2_organisation_and_version_control/code_structure.md): 64x64 images,
    augmentation, 10 epochs. This takes one to a few minutes on a laptop CPU.

    ```bash
    uv run python train.py     # models/model.pth
    ```

    The model should reach at least 80% on the test set, the same target as before. If you still have the
    `models/model.pth` you trained there, you can copy it in and skip training: it is the same architecture and the
    same plain state dict.

3. Look through `dataset.py` and `model.py`. **Why do the API and the training script both import `preprocess` from
    `dataset.py` instead of each having their own copy? What does the API answer with, and where does the model
    version come from?**

    ??? success "Solution"

        If training and serving each had their own preprocessing, they could drift apart without anyone noticing: a
        different resize, a missing EXIF rotation or a different scaling of the pixels, and the API would quietly feed
        the model inputs that look nothing like what it was trained on. This *training-serving skew* gives wrong
        answers, not errors. With one function in one place (`CLASSES`, `IMAGE_SIZE` and `CHANNELS` live there too),
        both sides do the same thing by construction. The API answers with the predicted class, its confidence
        (the softmax probability of that class) and the model version. The version is the start of the checkpoint
        file's SHA-256 hash (`sha-1a2b3c4d`), so two different models practically never report the same version. In the
        Closing the loop module the model comes from the W&B model registry instead, and the version with it.

## Instrumenting the API with Prometheus

[Prometheus](https://prometheus.io/) is the standard open-source system for metrics. It works by **pulling**: your
application keeps its metrics in memory and exposes their current values on an HTTP endpoint, usually `/metrics`, in a
simple [text format](https://prometheus.io/docs/instrumenting/exposition_formats/). Every few seconds the Prometheus
server fetches ("scrapes") that endpoint and stores the values as time series. The application never sends anything
anywhere; it only counts.

### ❔ Exercises

1. Read about the [metric types](https://prometheus.io/docs/concepts/metric_types/). **What is the difference between
    a counter, a gauge, a histogram and a summary? Which type would you use for the number of answered requests, for
    the time each request takes, and for the current number of images in a queue?**

    ??? success "Solution"

        * A **counter** only goes up (or resets to zero when the process restarts). Use it for things that happen: the
            number of answered requests, the number of errors. You almost never look at a counter's raw value, but at
            how fast it grows: `rate(...)`.
        * A **gauge** goes up and down. Use it for things that *are*: memory in use, the number of images in a queue,
            the temperature.
        * A **histogram** counts observations in buckets (for example "answered in under 10 ms") plus their sum and
            count. Use it for durations and sizes. Prometheus can compute quantiles such as p95 from the buckets, and
            the buckets of many instances can be added up.
        * A **summary** computes quantiles inside the application. They cannot be added up across instances, so
            histograms are usually the better choice.

        The number of requests is a counter, the time per request a histogram, the queue length a gauge.

2. Open `api.py` and fill in `TODO` 1 to 3 with the
    [`prometheus_client`](https://prometheus.github.io/client_python/instrumenting/) library (`TODO` 4 belongs to
    [Data drifting](data_drifting.md)):

    1. a **counter** `predict_requests_total` of answered requests, labelled with the predicted class;
    2. a **histogram** `predict_latency_seconds` of how long each answer takes;
    3. a **counter** `predict_errors_total` of rejected requests, labelled with the reason.

    Prometheus measures time in seconds, so the histogram is in seconds too. Our answers take milliseconds, so the
    default buckets (5 ms up to 10 s) would put almost everything in the first few. Use the millisecond-scale buckets
    given in the `TODO`.

    ??? example "The API with gaps: `api.py`"

        ```python linenums="1" title="api.py"
        --8<-- "s8_monitoring/exercise_files/monitoring_stack/api.py"
        ```

    ??? success "Solution"

        The lines that define and update the metrics are highlighted.

        ```python linenums="1" title="api_solution.py" hl_lines="28-38 83 90-91"
        --8<-- "s8_monitoring/exercise_files/monitoring_stack/api_solution.py"
        ```

        If you are stuck, `cp api_solution.py api.py` and carry on: the rest of the module works with either.

3. Start the API and send it an image:

    ```bash
    uv run uvicorn api:app --port 8000
    ```

    Open <http://localhost:8000/docs>, choose `POST /predict` → *Try it out*, upload an image from
    `data/rps/test/` and *Execute*. Then open <http://localhost:8000/metrics>. **Which of your three metrics have a
    value already? Why does one of them show only its `# HELP` and `# TYPE` lines?**

    ??? success "Solution"

        `predict_requests_total` has one sample, for the class that was predicted, and `predict_latency_seconds` has
        its buckets, `_count` and `_sum`. (The extra `_created` lines say when each series was created.)
        `predict_errors_total` shows only `# HELP` and `# TYPE`: it has a label,
        `reason`, and a labelled metric has one time series per label value. Nothing has been rejected yet, so no
        label value exists and there is no series to show. The series for `reason="not_an_image"` appears the first
        time that reason is counted. A metric without labels would show `0` right away.

        This matters later: until the first error, a query such as `sum(rate(predict_errors_total[1m]))` returns *no
        data*, not zero. Dashboards show an empty panel, and alerts have to be told what "no data" means.

4. **Why are there many more metrics on `/metrics` than the three you added? Which monitoring layer do they belong to?**

    ??? success "Solution"

        `prometheus_client` registers some collectors in its default registry by itself: `python_*` (garbage collector,
        interpreter version) and, on Linux only, `process_*` (resident memory, CPU seconds, open file descriptors, start
        time). On macOS and Windows you will see the `process_*` metrics once the API runs in a Linux container, in the
        next section. They describe the process, not the requests, so they belong to the **system** layer. The three
        metrics you added are the **service** layer. (If you only want your own metrics, you can create your own
        `CollectorRegistry` and expose that instead.)

5. Replay the RPS test set through the API, in a second terminal:

    ```bash
    uv run python traffic.py data/rps/test
    ```

    `traffic.py` sends the images in shuffled order under a neutral file name, so the API can't read the class from
    the file name, and mixes in a malformed request (not an image, a cut-off image, an empty file) about once every
    50 images, as real clients do. **How many requests were rejected, and for which reasons? Without the error
    counter, where would you have noticed them?**

    ??? example "The traffic script: `traffic.py`"

        ```python linenums="1" title="traffic.py"
        --8<-- "s8_monitoring/exercise_files/monitoring_stack/traffic.py"
        ```

    ??? success "Solution"

        About 7 of 379 requests, split over `not_an_image` (text and cut-off images) and `empty`, which you can read
        from `predict_errors_total`. Without the counter you would only see them as `400` lines in the API's log, or
        not at all if you don't read the log. A client that is silently failing is a service problem the model's
        accuracy will never show.

6. The solution comes with tests that run the API in-process with a tiny untrained model and synthetic images, with
    no data, network or Docker needed. Run them:

    ```bash
    uv run pytest test_api.py
    ```

    **Change the import in the `client` fixture from `api_solution` to `api` and run them against your own version.
    Which tests fail if you forget to count the errors?**

    ??? success "Solution"

        All five cases of `test_malformed_request_is_counted_as_an_error`. If you define the counter but never
        increment it, `test_metrics_expose_the_three_service_metrics` still passes, because `/metrics` shows the
        `# HELP` and `# TYPE` lines anyway. Only if you never define the counter does that test fail too.

## The local stack: Prometheus and Grafana

Prometheus stores the metrics and lets you query them with **PromQL**. [Grafana](https://grafana.com/oss/grafana/)
draws dashboards from those queries and sends alerts. Both run as containers next to the API, started by one compose
file. Every port is published on `127.0.0.1` only, so nothing is reachable from another machine. (The compose file
also starts a Pushgateway, and has a drift service that `up` leaves out: both belong to [Data drifting](data_drifting.md).)

??? example "The stack: `compose.yaml`, `api.dockerfile` and `prometheus.yml`"

    ```yaml linenums="1" title="compose.yaml"
    --8<-- "s8_monitoring/exercise_files/monitoring_stack/compose.yaml"
    ```

    ```dockerfile linenums="1" title="api.dockerfile"
    --8<-- "s8_monitoring/exercise_files/monitoring_stack/api.dockerfile"
    ```

    ```yaml linenums="1" title="prometheus.yml"
    --8<-- "s8_monitoring/exercise_files/monitoring_stack/prometheus.yml"
    ```

### ❔ Exercises

1. Stop the `uvicorn` from before (++ctrl+c++) and start the stack. The first build takes a few minutes, mostly to
    download torch; later builds take seconds. The image serves `api.py`, so fill in its gaps first (or copy the
    solution over it): with the gaps still open, the stack runs but your three metrics never appear.

    ```bash
    docker compose up -d --build
    docker compose ps
    ```

    Open Prometheus at <http://localhost:9090>, then *Status* → *Target health*. The `api` target should be **UP**.
    **The Prometheus configuration scrapes `api:8000`, not `localhost:8000`. Why?**

    ??? success "Solution"

        Each container has its own network namespace, so `localhost` inside the Prometheus container is the
        Prometheus container itself. Compose puts all services on one network where each is reachable by its service
        name, so the API is `api:8000`. The same goes for Grafana reaching Prometheus at `http://prometheus:9090`. The
        `127.0.0.1:8000:8000` port mapping is only for you, on the host.

2. Generate some steady traffic (about a minute) and try these four starter queries in Prometheus, under *Query*, in
    the *Graph* tab:

    ```bash
    uv run python traffic.py data/rps/test --repeat 5 --delay 0.03
    ```

    ```txt
    sum(rate(predict_requests_total[1m]))
    histogram_quantile(0.95, sum by (le) (rate(predict_latency_seconds_bucket[1m])))
    sum(rate(predict_errors_total[1m]))
    sum by (predicted_class) (rate(predict_requests_total[1m]))
    ```

    **What does each query show, in which unit? What is the p95 latency? Is the service healthy?**

    ??? success "Solution"

        1. The **request rate**: answered requests per second, averaged over the last minute. `rate()` turns an
            ever-growing counter into a per-second speed, and handles the counter resetting when the API restarts.
        2. The **p95 latency** in seconds: 95% of the requests in the last minute were answered faster than this.
            `histogram_quantile` estimates it from the buckets, so it is only as precise as the buckets around it.
            Expect a few milliseconds to a few tens of milliseconds on a laptop.
        3. The **error rate**: rejected requests per second. Divide it by the total to get the share of requests that
            fail, which is what you alert on later.
        4. The **requests by predicted class**, one line per class. This one sits on the border between the service
            and the model layer: it is counted per request, but a change in the mix of predictions is an early hint
            that the input has changed.

        The service is healthy if the target is up, the latency is low and stable, and the error share stays at the
        level the traffic script causes (about 2%).

3. Open Grafana at <http://localhost:3000>. The Prometheus data source is already there: Grafana loads it at every
    start from `grafana/provisioning/datasources/prometheus.yml`. Build a dashboard (*Dashboards* → *New* → *New
    dashboard*, then *Add row* in the edit pane on the right) with four **rows**, one per monitoring layer: system,
    service, data and model. **Which of the metrics and queries from above belongs in which row?** The data and model
    rows stay placeholders until the next module.

    ??? success "Solution"

        | Row | Panels |
        | --- | --- |
        | System | target up, memory and CPU of the API process (`up` and the `process_*` metrics) |
        | Service | request rate (answered and rejected), p95 latency, errors by reason, requests by predicted class |
        | Data | placeholder: drift of the image features, from [Data drifting](data_drifting.md) |
        | Model | placeholder: share of predicted classes against the reference data, mean confidence |

        Set the unit of each panel (*Standard options* → *Unit*): requests/sec, seconds, bytes. A latency of `0.004`
        is easy to misread; `4 ms` is not.

4. Your dashboard lives only in Grafana's database, inside the `grafana-data` volume. Make it reproducible: save it,
    leave edit mode, and export it with the *Export* icon in the right-hand sidebar → *Export as code* → *Download
    file*, with the default format and *Share dashboard with another instance* left **off**. Save the file as
    `grafana/dashboards/monitoring.json`, then throw away everything and start again:

    ```bash
    docker compose down -v      # -v also deletes the volumes: Grafana's database and Prometheus' data
    docker compose up -d
    ```

    **Is your dashboard still there? Why does this matter once the stack moves to another machine?**

    ??? success "Solution"

        Yes: at start-up Grafana loads every JSON file in `/etc/grafana/dashboards`, which `compose.yaml` mounts from
        `grafana/dashboards/` (the provider is configured in `grafana/provisioning/dashboards/dashboards.yml`). A
        dashboard clicked together by hand would have been deleted with the volume. What lives in files can be
        reviewed, kept in git and moved to a new machine; that is exactly what you do next, when the stack moves to a
        VM. The panels refer to the data source by its uid, `prometheus`, which is fixed in the provisioning file, so
        the dashboard works on any machine with the same file.

        Grafana 13 exports a dashboard built in its editor as a *v2 resource* (it starts with
        `"apiVersion": "dashboard.grafana.app/v2"`), while our solution file below uses the older classic JSON model.
        Grafana loads both from the provisioning folder.

        Our dashboard, if you want to compare or skip ahead (copy it to `grafana/dashboards/`):

        ```json linenums="1" title="grafana/dashboard_solution.json"
        --8<-- "s8_monitoring/exercise_files/monitoring_stack/grafana/dashboard_solution.json"
        ```

## Moving the stack to the cloud

In the cloud the API runs on **Cloud Run**, as in [Cloud Deployment](../s7_deployment/cloud_deployment.md).
Prometheus and Grafana can't run there: Cloud Run scales to zero and restarts containers whenever it likes, and a
monitoring system has to be running exactly when everything else is not. So they run on an always-on **Compute Engine
VM**, which you size yourself.

!!! warning "This part costs money"

    The VM and the Cloud Run service with a minimum of one instance are billed every hour they exist, whether you use
    them or not. The next modules reuse both, so keep them until the end of the day, but stop them as described in
    [Stop what is billed](#stop-what-is-billed) when you are done.

### ❔ Exercises

1. Build the API image for `linux/amd64` (needed on Apple Silicon, harmless elsewhere) and push it to Artifact Registry.
    The upload is about 300 MB, so this takes from under a minute to about 10 minutes, depending on your connection.
    `gcloud services enable` turns on the three APIs this module uses; in a project where they are already on, it
    does nothing.

    ```bash
    export PROJECT=$(gcloud config get-value project) REGION=europe-west1 ZONE=europe-west1-b
    gcloud services enable run.googleapis.com compute.googleapis.com artifactregistry.googleapis.com
    gcloud artifacts repositories create monitoring --repository-format=docker --location=$REGION
    gcloud auth configure-docker $REGION-docker.pkg.dev
    export IMAGE=$REGION-docker.pkg.dev/$PROJECT/monitoring/classifier-api:v1
    docker build --platform linux/amd64 -f api.dockerfile -t $IMAGE .
    docker push $IMAGE
    ```

2. Deploy it to Cloud Run with **exactly one instance** and **instance-based billing** (about 2 minutes):

    ```bash
    gcloud run deploy classifier-api --image=$IMAGE --region=$REGION \
        --min-instances=1 --max-instances=1 --no-cpu-throttling \
        --memory=1Gi --allow-unauthenticated
    ```

    `--no-cpu-throttling` is how `gcloud` spells instance-based billing (formerly "CPU always allocated"). Replay some
    traffic against the URL `gcloud` printed, and look at its `/metrics`:

    ```bash
    export API_URL=$(gcloud run services describe classifier-api --region=$REGION --format='value(status.url)')
    uv run python traffic.py data/rps/test --url $API_URL
    curl -s $API_URL/metrics | grep predict_
    ```

    **Why do we pin the service to exactly one instance, and why instance-based billing?**

    ??? success "Solution"

        The metrics live in the memory of the instance that counted them. With exactly one instance, every scrape of the
        URL reaches the same counters, so the numbers Prometheus stores are right. `--min-instances=1` keeps that
        instance from scaling to zero (which would reset every counter), `--max-instances=1` keeps a second one from
        appearing, apart from a short overlap when you deploy a new version. With request-based billing Cloud Run
        throttles the CPU outside of requests; with instance-based billing the instance keeps its CPU between requests,
        which the next module needs when the API writes the production window in the background. You pay for the
        instance all the time in both models: at one rate with instance-based billing, and at a lower rate while it is
        idle with request-based billing.

!!! warning "Why scraping a Cloud Run URL breaks once the service autoscales"

    Prometheus scrapes one URL, but behind it Cloud Run load-balances over all running instances. With three instances,
    each scrape reaches a random one, and each instance has its own counters: one scrape sees 120 requests, the next
    40, the next 300. `rate()` reads every drop as a counter reset and the graphs turn into noise. When an instance is
    shut down, its counts disappear with it. The setup in this module is therefore only correct while
    `max-instances=1`, which is fine for learning and wrong for a real service. Production setups do one of two
    things instead:

    * collect inside each instance: a collector runs as a **sidecar** container next to every instance, for example
        the [Managed Service for Prometheus sidecar for Cloud Run](https://cloud.google.com/stackdriver/docs/managed-prometheus/cloudrun-sidecar),
        and labels the metrics with the instance they came from;
    * **push** instead of being pulled: each instance sends its metrics with OTLP (see [OpenTelemetry](#opentelemetry)
        below) to a collector or to Prometheus' OTLP receiver.

!!! danger "Everything is public, `/metrics` included"

    `--allow-unauthenticated` makes every endpoint public. Anyone with the URL can read how much traffic you get and
    what your model predicts, and Cloud Run serves a container on a single port, so you can't hide `/metrics` on a
    second one. That is acceptable for these exercises. In a real service you would require authentication on the
    endpoint, or use the sidecar or push setups above, which don't expose metrics on the public URL at all.

    Anyone can also send anything to `/predict`. A file of a few hundred kB can unpack to gigabytes, and older versions
    of the packages that parse uploads have known vulnerabilities. That is why `decode` in `dataset.py` only accepts
    JPEG and PNG images of up to 25 megapixels, and why you should keep the versions in `requirements.txt` up to date.
    The limit is per request: many large images at once can still use up the memory and restart the instance, which is
    one more reason to require authentication in a real service.

### ❔ Exercises

1. Before you create the VM, decide how big it has to be. Measure what Prometheus and Grafana use on your laptop while
    traffic runs:

    ```bash
    uv run python traffic.py data/rps/test --repeat 10 --delay 0.03 &
    docker stats --no-stream monitoring-stack-prometheus-1 monitoring-stack-grafana-1
    docker system df -v | grep monitoring-stack     # how much disk the volumes use so far
    gcloud compute machine-types list --zones=$ZONE --filter="name~'^e2-'"
    ```

    Click around your Grafana dashboard while you measure: Grafana uses most when someone is looking. **How much CPU
    and memory does the stack use? What else runs on the VM, and how much headroom do you add? Which machine type do
    you choose, and what does it cost per month?** Write the numbers down; you will check them on the VM.

    ??? success "Solution"

        There is no single right answer, only a method:

        1. Take the peak, not the average, of the CPU and memory columns of `docker stats` for each container, and add
            them up.
        2. Add what runs besides the containers: the operating system and the Docker daemon need a few hundred MB.
        3. Add what is coming: the next module adds a Pushgateway and a scheduled drift job on the same VM, and the
            drift job loads images into memory. Prometheus also grows with the number of time series and how long it
            keeps them (15 days by default); `docker system df -v` tells you the disk side.
        4. Add headroom, for example 50%: a VM that swaps or kills Prometheus for lack of memory stops monitoring
            exactly when you need it.
        5. Pick the smallest machine type above that, and look up its price in the
            [pricing calculator](https://cloud.google.com/products/calculator). Shared-core types (`e2-micro`,
            `e2-small`, `e2-medium`) are cheap and fine for bursty, light load, but check their memory against your
            sum.

        If you guessed wrong, you can change the machine type later: stop the VM,
        `gcloud compute instances set-machine-type`, start it again.

2. Create the VM with the machine type you chose and install Docker on it. This takes a few minutes. The first
    `gcloud compute ssh` also creates an SSH key for you and asks for a passphrase.

    ```bash
    gcloud compute instances create monitoring-vm --zone=$ZONE --machine-type=YOUR_MACHINE_TYPE \
        --image-family=ubuntu-2404-lts-amd64 --image-project=ubuntu-os-cloud --boot-disk-size=20GB
    gcloud compute ssh monitoring-vm --zone=$ZONE --command \
        "sudo apt-get update && sudo apt-get install -y docker.io docker-compose-v2 && sudo usermod -aG docker \$USER"
    ```

    We create **no firewall rules**. The only way into the VM from the internet is SSH, through the
    `default-allow-ssh` rule of the default network (which also allows RDP on port 3389, but nothing listens on it on
    Ubuntu), and Prometheus and Grafana listen on the VM's `127.0.0.1` only.

3. On your laptop, fill in the `TODO` in `prometheus.cloud.yml` with the host name of your Cloud Run service:

    ```yaml linenums="1" title="prometheus.cloud.yml"
    --8<-- "s8_monitoring/exercise_files/monitoring_stack/prometheus.cloud.yml"
    ```

    Then copy the configuration to the VM. The API stays on Cloud Run, so the VM needs no code, data or model:

    ```bash
    gcloud compute ssh monitoring-vm --zone=$ZONE --command "mkdir -p ~/monitoring_stack"
    gcloud compute scp --zone=$ZONE --recurse compose.yaml prometheus.cloud.yml grafana monitoring-vm:~/monitoring_stack/
    ```

    Finally, start Prometheus and Grafana on the VM (pulling the images takes a minute or two):

    ```bash
    gcloud compute ssh monitoring-vm --zone=$ZONE
    cd ~/monitoring_stack
    PROMETHEUS_CONFIG=./prometheus.cloud.yml docker compose up -d prometheus grafana
    docker stats --no-stream
    ```

    ??? success "Solution"

        The target is the host name only, without `https://` and without a path: `scheme: https` makes Prometheus use
        HTTPS on port 443, and `/metrics` is the default path.

        ```yaml
            static_configs:
              - targets: ["classifier-api-abc123xyz-ew.a.run.app"]
        ```

        `echo $API_URL | sed 's#https://##'` gives you the host name. `gcloud run deploy` may print a second URL of
        the form `classifier-api-<project number>.<region>.run.app`; both reach the same service. If you change the
        file on the VM after starting, restart Prometheus:
        `PROMETHEUS_CONFIG=./prometheus.cloud.yml docker compose up -d --force-recreate prometheus`.

4. Leave the VM (`exit`) and reach Grafana through an **SSH tunnel** from your laptop. Stop your local stack first
    (`docker compose down`), because the tunnel uses the same ports:

    ```bash
    gcloud compute ssh monitoring-vm --zone=$ZONE -- -N -L 3000:localhost:3000 -L 9090:localhost:9090
    ```

    The command prints nothing and has to keep running, so use a **second terminal** on your laptop, in the same
    folder, for everything that follows. It does not know your variables yet, so set them again:

    ```bash
    export REGION=europe-west1 ZONE=europe-west1-b
    export API_URL=$(gcloud run services describe classifier-api --region=$REGION --format='value(status.url)')
    ```

    While the tunnel runs, <http://localhost:3000> on your laptop is Grafana on the VM, and <http://localhost:9090> is
    its Prometheus. Check that the `api` target is up (the `pushgateway` target stays down until the next module) and
    that your provisioned dashboard is there, then replay traffic against Cloud Run and watch it arrive. **Who on the
    internet can reach Grafana now? What happens to the monitoring when you close the tunnel?**

    ??? success "Solution"

        Only someone who can SSH into the VM, which `gcloud compute ssh` limits to members of your project with the
        right IAM role. Nothing listens on a public port: there is no firewall rule for 3000 or 9090, and the
        containers publish on `127.0.0.1` only, so even a firewall mistake would not expose them. That matters here,
        because this Grafana makes every visitor an admin. Closing the tunnel only closes your window into it:
        Prometheus keeps scraping and Grafana keeps evaluating alerts on the VM.

        For an even stricter setup, let SSH in only through Google's
        [Identity-Aware Proxy](https://cloud.google.com/iap/docs/using-tcp-forwarding): add a firewall rule that allows
        port 22 from the proxy's range `35.235.240.0/20`, then delete `default-allow-ssh` and connect with
        `--tunnel-through-iap`. The VM's SSH port is then no longer open to the internet.

5. Check your sizing. Replay traffic in the second terminal and click around the dashboard:

    ```bash
    uv run python traffic.py data/rps/test --url $API_URL --repeat 3 --delay 0.03
    ```

    Meanwhile, log in to the VM from a **third terminal**, look at what the stack uses, and leave again with `exit`:

    ```bash
    gcloud compute ssh monitoring-vm --zone=europe-west1-b     # or the zone you chose
    docker stats --no-stream
    free -m
    ```

    **Was your estimate right?**

## Alerting

A dashboard only helps when someone looks at it. An alert is a query that Grafana evaluates on a schedule, which sends a
message when the result crosses a threshold for long enough. The hard part is not the mechanics, it is choosing what
deserves to wake someone up. Too many alerts and people stop reading them (alert fatigue); too few and real problems
go unnoticed.

The rule of thumb is **alert on symptoms, put drift on dashboards.** Page a human for what users feel right now: the
service fails requests, or answers slowly. Those are symptoms, they are clear-cut, and someone can act on them at once.
Data drift and model-layer signals are different: a drift statistic crossing a threshold does not mean that users are
affected, the thresholds are judgement calls, and the right response (look into it, collect labels, retrain) is days of
work, not a 3 a.m. fix. They belong on the dashboard you look at during the day, which is where the next module puts
them.

### ❔ Exercises

1. Create a channel for alerts in Discord: on a server you own (create one if needed), *Edit Channel* → *Integrations*
    → *Webhooks* → *New Webhook* → *Copy Webhook URL*. Treat the URL as a secret: anyone who has it can post to your
    channel. Don't commit it.

2. In the VM's Grafana, through the tunnel, add a **contact point**: *Alerting* → *Contact points* → *Create contact
    point*, integration **Discord**, paste the webhook URL. Use *Test* to check that a message arrives. The contact
    point is stored in the `grafana-data` volume on the VM, not in your files.

3. Create an **alert rule** on the share of failing requests (*Alerting* → *Alert rules* → *New alert rule*). Fire
    when more than 5% of requests fail for a minute, and send it to your Discord contact point. **What do you set for
    "no data", and why?**

    ??? success "Solution"

        * Query (data source Prometheus):

            ```txt
            sum(rate(predict_errors_total[1m]))
              / ((sum(rate(predict_requests_total[1m])) or vector(0)) + sum(rate(predict_errors_total[1m])))
            ```

            The `or vector(0)` matters when *every* request fails after a restart. Then `predict_requests_total` has
            no series yet, and without it the whole expression returns no data: the alert would stay silent during a
            total outage. With it, the share is `1`.

        * Alert condition: the query is above `0.05` (in the advanced options: *Reduce* with *Last*, then
            *Threshold* is above `0.05`).
        * Folder and evaluation group: any, evaluated every `1m`, with a pending period of `1m`.
        * *Configure no data and error handling*: set **Alert state if no data** to **Normal**. Until the first error
            the error counter has no series at all (the `# HELP`/`# TYPE` exercise), so the query returns no data,
            which here means that nothing has failed. When the traffic stops after some errors, the share becomes
            `0/0 = NaN`, which is not above the threshold either. If the API itself is down, this rule sees nothing.
            The signal for that is `up{job="api"}`, and a good second alert fires when it is below `1`.
        * Contact point: your Discord contact point. Add a summary, for example *More than 5% of /predict requests
            fail*.

        The rule only sees the failures your code counts. If the model itself raises an exception, FastAPI answers
        with a `500` and neither counter moves. A real service therefore also counts responses by status code, in a
        middleware or with the platform's own request metrics (on the *Metrics* tab of a Cloud Run service).

        A p95 latency rule works the same way, with
        `histogram_quantile(0.95, sum by (le) (rate(predict_latency_seconds_bucket[1m])))` and a threshold in seconds.

4. Trigger it on purpose from the second terminal, with one malformed request for every second image:

    ```bash
    uv run python traffic.py data/rps/test --url $API_URL --malformed-every 2 --repeat 3 --delay 0.1
    ```

    Watch the rule go from *Normal* to *Pending* to *Firing* under *Alerting* → *Alert rules*, and the message arrive
    in Discord. A few minutes after the traffic stops, a *Resolved* message follows. **How long did it take from the
    first bad request to the message? Which settings add up to that delay?**

    ??? success "Solution"

        Usually two to four minutes. The delay adds up from the scrape interval (15 s on the VM), the time until errors
        make up more than 5% of the `[1m]` window of `rate()`, the evaluation interval (1 min), the pending period (1
        min) and the notification policy's group wait (30 s by default). Each of them trades speed against false alarms:
        a shorter pending period pages you for every short blip.

## OpenTelemetry

Prometheus metrics are one kind of telemetry; logs and traces (the path of one request through several services) are
the other two. [OpenTelemetry](https://opentelemetry.io/) (OTel) is the vendor-neutral standard for producing all
three: you instrument your code once with the OTel SDK, and send the data with its protocol, **OTLP**, to an
**OpenTelemetry Collector** that processes it and forwards it to whatever backend you use. Prometheus itself can take
metrics pushed over OTLP through its [OTLP receiver](https://prometheus.io/docs/guides/opentelemetry/), which is the
push answer to the autoscaling problem above. We use `prometheus_client` in this course because pull-based metrics are
the simplest to see and reason about, but in a new production system OTel is a good default.

## Apply it to your project

Do these in project time, not during the module:

1. Instrument your project's API with a request counter, a latency histogram with buckets that fit your latencies, and
    an error counter by reason.
2. Run Prometheus and Grafana for your project on an always-on VM that you sized from measurements, reached through an
    SSH tunnel, with the dashboard and data source provisioned from files in your repository.
3. Add a Grafana alert on a service metric that notifies a channel your group reads.

## Stop what is billed

The next module, [Data drifting](data_drifting.md), adds to the same VM and service. When you are done for the day:

```bash
export REGION=europe-west1 ZONE=europe-west1-b     # again, if you opened a new terminal
# The API: allow it to scale to zero (it then costs nothing while idle) ...
gcloud run services update classifier-api --region=$REGION --min-instances=0
# ... and stop the VM (you still pay a little for its disk, and for the image in Artifact Registry).
gcloud compute instances stop monitoring-vm --zone=$ZONE
```

To continue, `gcloud compute instances start monitoring-vm --zone=$ZONE` (the containers start by themselves) and set
`--min-instances=1` again. When you are done with the session for good, delete everything:

```bash
gcloud run services delete classifier-api --region=$REGION
gcloud compute instances delete monitoring-vm --zone=$ZONE
gcloud artifacts repositories delete monitoring --location=$REGION
```
