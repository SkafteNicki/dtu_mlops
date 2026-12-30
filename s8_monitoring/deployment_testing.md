![Logo](../figures/icons/gcp.png){ align=right width="130"}

# Deployment testing

---

!!! info "Optional Module"

At the end of [Closing the loop](closing_the_loop.md), a retrained model is promoted if it beats the live model on the
holdout set. That gate is an *offline* evaluation: it compares two models on a fixed set of photos before either of
them sees a user. A holdout set cannot capture real users sending real data. The images people send can differ from any
fixed set in subtle ways, and we retrain and redeploy models far more often than a traditional software team ships new
code.

**Deployment testing** (also called *testing in production* or *progressive delivery*) covers the strategies for
exposing a **candidate model** to production traffic in a controlled way, comparing it with the **live model** (the one
serving production traffic right now), and then either promoting it or rolling it back. This module covers the three
most common strategies, ordered by how much risk they put on users:

* Shadow deployment: the candidate receives a copy of live traffic, but its answers are never returned to users.
* Canary deployment: the candidate serves a small share of the traffic, which grows step by step, with automatic
    rollback as soon as a guardrail fails.
* A/B testing: the live model and the candidate split the traffic for a fixed period, and the split is analysed
    statistically to decide which one is better.

These strategies are often chained together, with each stage exposing the candidate to more users as confidence in it
grows:

```mermaid
flowchart LR
    A[Offline evaluation<br/>holdout set, unit + API tests] --> B[Shadow deployment<br/>0% of users affected]
    B --> C[Canary deployment<br/>5% → 25% → 50%]
    C --> D[A/B test<br/>statistical comparison]
    D --> E[Full rollout<br/>100% of users]
    B -. problems found .-> R[Roll back /<br/>back to development]
    C -. guardrail violated .-> R
    D -. no improvement .-> R
```

Google Cloud's architecture guide on
[application deployment and testing strategies](https://web.archive.org/web/20240428093229/https://cloud.google.com/architecture/application-deployment-and-testing-strategies)
(now only available in the web archive) summarizes these strategies in the following table, which also includes the
pure *deployment* strategies (recreate, rolling update, blue/green) for comparison:

| Pattern                                                                        | Zero downtime | Real production traffic testing | Releasing to users based on conditions | Rollback duration                       | Impact on hardware and cloud costs                                         |
| ------------------------------------------------------------------------------ | ------------- | ------------------------------- | -------------------------------------- | --------------------------------------- | -------------------------------------------------------------------------- |
| **Recreate**: v1 is terminated, then v2 is rolled out                          | ✗             | ✗                               | ✗                                      | Fast but disruptive because of downtime | No extra setup required                                                    |
| **Rolling update**: v2 gradually replaces v1                                   | ✓             | ✗                               | ✗                                      | Slow                                    | Can require extra setup for surge upgrades                                 |
| **Blue/green**: v2 is released alongside v1, traffic is switched after testing | ✓             | ✗                               | ✗                                      | Instant                                 | Need to maintain blue and green environments simultaneously                |
| **Canary**: v2 is released to a subset of users, followed by a full rollout    | ✓             | ✓                               | ✗                                      | Fast                                    | No extra setup required                                                    |
| **A/B**: v2 is released, under specific conditions, to a subset of users       | ✓             | ✓                               | ✓                                      | Fast                                    | No extra setup required                                                    |
| **Shadow**: v2 receives real-world traffic without impacting user requests     | ✓             | ✓                               | ✗                                      | Does not apply                          | Need to maintain parallel environments to capture and replay user requests |

## Setting up the exercises

This module builds on the RPS API and the monitoring stack from [System monitoring](monitoring.md). The files for this
module are in the same folder, so the `monitoring_stack` folder you copied there already contains them. Everything runs
on your laptop, so you can experiment without paying for cloud resources. Each of the three strategies also has an
optional part that does the same on [Cloud Run](../s7_deployment/cloud_deployment.md).

The scripts need a few more packages. If you work in your own copy of the folder rather than a clone of the course
repository, add them to its environment:

```bash
uv add typer scipy matplotlib httpx
```

Both versions are served by your `api.py`, so the gaps in it must be filled in. If you did not finish System
monitoring, copy the solution over it with `cp api_solution.py api.py`.

We need two model versions:

* v1, the live model: the model you trained in S2, or with `train.py` in System monitoring. It has only seen the
    computer-generated images of the RPS dataset. On real phone photos, a model like this predicts *rock* for nearly
    everything and is no better than chance.
* v2, the candidate model: the same recipe retrained with a few of your own labelled phone photos mixed in. If you
    trained a candidate in Closing the loop, use that one. Otherwise `train_candidate.py` trains it on batch-000 plus a
    folder of photos. About 5 photos per class take the model from chance level to above 90% on real photos.

Both versions are served by the same API as in System monitoring. `faulty_api.py` wraps it so that we can also inject
faults and see what a bad deployment looks like:

* `MODEL_CHECKPOINT` selects the checkpoint to serve, as before.
* `FAILURE_RATE` makes that share of the requests fail with an HTTP 500.
* `EXTRA_LATENCY_MS` adds that many milliseconds to every prediction.

The faults happen inside the timed part of `/predict`, so they show up in the metrics Prometheus scrapes: an injected
failure is counted in `predict_errors_total` with `reason="injected"`.

```mermaid
flowchart LR
    U[user_traffic.py<br/>simulated users] -->|POST /predict<br/>X-User-ID header| R[router / proxy<br/>:8000]
    R --> V1[faulty_api.py<br/>models/v1.pth<br/>:8001]
    R --> V2[faulty_api.py<br/>models/v2.pth<br/>:8002]
    P[Prometheus<br/>:9090] -. scrapes /metrics .-> V1
    P -. scrapes /metrics .-> V2
```

### ❔ Exercises

1. Take 10 to 20 photos of your own hand per class (rock, paper and scissors) with your phone, on whatever background you
    like. If you took photos for Data drifting, reuse them. Sort them into two folders with one subfolder per class:

    ```txt
    photos/
    ├── train/      # about 5 photos per class, for training the candidate
    │   ├── paper/
    │   ├── rock/
    │   └── scissors/
    └── holdout/    # the rest, only ever sent as traffic
        ├── paper/
        ├── rock/
        └── scissors/
    ```

    ??? tip "Photos from a video"

        A quick way to get many photos is to film each gesture for a few seconds while you move and turn your hand,
        and extract frames with `ffmpeg -i rock.mp4 -vf fps=4 frames/rock-%02d.jpg`. Neighbouring frames are almost
        identical, so take the training photos from the start of each video and the holdout photos from the end, and
        never mix them. Otherwise the holdout photos are near-copies of training photos.

    Why must the photos in `photos/holdout` never be used for training?

    ??? success "Solution"

        We send `photos/holdout` as traffic and measure how often each model is right. If the candidate had been
        trained on those photos, we would measure how well it remembers its training data instead of how well it works
        on new photos, and the candidate would look better than it is. The holdout set in Closing the loop never enters
        `bronze/` for the same reason.

2. Create the two checkpoints:

    ```bash
    cp models/model.pth models/v1.pth
    uv run python train_candidate.py --photos photos/train --out models/v2.pth     # a few minutes
    ```

    or copy the candidate from Closing the loop to `models/v2.pth`. Then start both versions and Prometheus. Stop the
    System monitoring stack first, as both use port 9090:

    ```bash
    docker compose down
    docker compose -f compose.deployment.yaml up -d --build
    ```

    Version a (`models/v1.pth`) answers on port 8001 and version b (`models/v2.pth`) on port 8002. Check that
    `curl localhost:8001/health` and `curl localhost:8002/health` report two different model versions.

    ??? example "Only for the optional Cloud Run exercises: build and push the images"

        This uses the Artifact Registry repository `monitoring` from System monitoring. If you deleted it, create it
        again with the commands from there. `deployment.dockerfile` contains both checkpoints, and `proxy.dockerfile`
        holds both the router and the shadow proxy (`APP` picks which one runs).

        ```bash
        export PROJECT=$(gcloud config get-value project) REGION=europe-west1 ZONE=europe-west1-b
        export REGISTRY=$REGION-docker.pkg.dev/$PROJECT/monitoring
        docker build --platform linux/amd64 -f deployment.dockerfile -t $REGISTRY/classifier-api-versions:v1 .
        docker build --platform linux/amd64 -f proxy.dockerfile -t $REGISTRY/traffic-proxy:v1 .
        docker push $REGISTRY/classifier-api-versions:v1
        docker push $REGISTRY/traffic-proxy:v1
        ```

        ```dockerfile linenums="1" title="proxy.dockerfile"
        --8<-- "s8_monitoring/exercise_files/monitoring_stack/proxy.dockerfile"
        ```

    ??? example "The compose file and the Prometheus configuration"

        ```yaml linenums="1" title="compose.deployment.yaml"
        --8<-- "s8_monitoring/exercise_files/monitoring_stack/compose.deployment.yaml"
        ```

        ```yaml linenums="1" title="prometheus.deployment.yml"
        --8<-- "s8_monitoring/exercise_files/monitoring_stack/prometheus.deployment.yml"
        ```

        ```python linenums="1" title="faulty_api.py"
        --8<-- "s8_monitoring/exercise_files/monitoring_stack/faulty_api.py"
        ```

3. Look at `user_traffic.py`. In contrast to `traffic.py` from System monitoring, it simulates many *users*: every
    request carries an `X-User-ID` header, and every answer is logged together with the true label of the image. Why is
    it useful that the answer of the API contains the `model_version` field when two versions serve traffic at the same
    time?

    ??? success "Solution"

        When several versions of an application serve traffic at the same time, we need to know which version produced
        each answer. Without it, errors, latencies and wrong predictions cannot be attributed to a specific version.
        Putting the version in the answer (and in the logs and metrics) is the simplest way to do this.

        ```python linenums="1" title="user_traffic.py"
        --8<-- "s8_monitoring/exercise_files/monitoring_stack/user_traffic.py"
        ```

4. Send traffic to each version directly, first the RPS test set and then your own photos:

    ```bash
    uv run python user_traffic.py data/rps/test --url http://localhost:8001 --n-requests 500
    uv run python user_traffic.py data/rps/test --url http://localhost:8002 --n-requests 500
    uv run python user_traffic.py photos/holdout --url http://localhost:8001 --n-requests 500
    uv run python user_traffic.py photos/holdout --url http://localhost:8002 --n-requests 500
    ```

    What is the accuracy of each version on each folder?

    ??? success "Solution"

        In our runs (5 training photos per class, frames from three short phone videos) both versions were around 90%
        to 95% on the RPS test set. On the photos they differed: v1 predicted *rock* for every photo and landed at
        chance level (33%), while v2 got 93% right. The traffic we compare the models on matters as much as the models
        themselves. On the test set the candidate looks like a small improvement, and on real photos it behaves like a
        different model.

---

## Shadow deployment

We start with the safest strategy. In a **shadow deployment** (also called *traffic mirroring* or *dark launching*)
the candidate runs alongside the live model. Every incoming request is sent to the live model as usual, and a copy is
sent to the candidate. Users only receive the answer from the live model, while the answer from the candidate is logged
and compared afterwards.

<figure markdown>
![Image](figures/deployment_testing_shadow.svg){ width="400" }
<figcaption>
In a shadow deployment the load balancer mirrors production traffic to the new version. Only the responses from
version 1 are returned to the user.
<a href="https://web.archive.org/web/20240428093229/https://cloud.google.com/architecture/application-deployment-and-testing-strategies">
Image credit </a>
</figcaption>
</figure>

For machine learning models, a shadow deployment lets us:

* Run the candidate on real production inputs, including the edge cases that never made it into the holdout set.
* Compare the predictions of the live model and the candidate on identical inputs, which tells us more than comparing
    two aggregate metrics.
* Measure the latency and resource usage of the candidate under real production load.
* Do all of this without affecting users, because no user ever sees a shadow prediction.

The main drawbacks are cost (we run two full versions of our model) and complexity. Two things need particular care:

1. Side effects. The shadow version must not change anything that users can observe. If our application writes to a
    database, sends emails or calls a payment service, the shadow version needs to use stubs instead. Otherwise the
    customer might, as the Google guide puts it, pay twice for their order. In our case this includes the production
    window: if both versions store every request, each image ends up in it twice.
2. Latency. The shadow call must never slow down the user's request. If the proxy waits for both the live and the
    shadow answer before answering, users pay the latency of the slower of the two models.

The two ways of implementing a shadow proxy differ on this point:

=== "Naive (synchronous) shadowing"

    ```mermaid
    sequenceDiagram
        participant User
        participant Proxy
        participant Primary as Primary (v1)
        participant Shadow as Shadow (v2)
        User->>Proxy: POST /predict
        par
            Proxy->>Primary: request
            Primary-->>Proxy: prediction
        and
            Proxy->>Shadow: copy of request
            Shadow-->>Proxy: prediction (slow!)
        end
        Proxy-->>User: primary prediction
        Note over User,Proxy: user waits for max(primary, shadow)
    ```

=== "Fire-and-forget (asynchronous) shadowing"

    ```mermaid
    sequenceDiagram
        participant User
        participant Proxy
        participant Primary as Primary (v1)
        participant Shadow as Shadow (v2)
        User->>Proxy: POST /predict
        Proxy->>Primary: request
        Proxy-)Shadow: copy of request (background task)
        Primary-->>Proxy: prediction
        Proxy-->>User: primary prediction
        Note over User,Proxy: user only waits for primary
        Shadow-->>Proxy: prediction
        Proxy->>Proxy: log comparison
    ```

In production you usually do not write the shadow proxy yourself. Most load balancers and service meshes can mirror
traffic, for example [Istio](https://istio.io/latest/docs/tasks/traffic-management/mirroring/),
[NGINX](https://nginx.org/en/docs/http/ngx_http_mirror_module.html) or any implementation of the Kubernetes
[Gateway API](https://gateway-api.sigs.k8s.io/guides/http-request-mirroring/), which can also mirror just a
percentage of the requests. Some model serving frameworks, such as [Seldon Core](https://docs.seldon.ai/seldon-core-2/user-guide/experiment),
also have built-in support for shadow models. Cloud Run does not support traffic mirroring, because its traffic
splitting always sends each request to exactly one revision. We therefore implement a small shadow proxy ourselves,
which also shows what the tools do under the hood.

### ❔ Exercises

1. Implement a shadow proxy in a file called `shadow_proxy.py`. It should be a FastAPI application with a
    `/predict` endpoint that

    * forwards the request to a primary service and returns its answer to the user,
    * sends a copy of the request to a shadow service,
    * logs both predictions, both latencies and whether they agree, as one JSON line per request.

    The URLs of the primary and shadow services should be configurable through the environment variables
    `PRIMARY_URL` and `SHADOW_URL`. Start with the naive version that uses `#!python asyncio.gather` to call both
    services at the same time and waits for both answers.

    ??? tip "Forwarding an upload unchanged"

        The API expects a multipart upload. The proxy does not need to understand it: read the raw body with
        `#!python await request.body()` (with `request: fastapi.Request` as the endpoint argument) and send it on with
        the same `content-type` header:

        ```python
        body, content_type = await request.body(), request.headers.get("content-type", "")
        response = await client.post(f"{url}/predict", content=body, headers={"content-type": content_type})
        ```

    ??? tip "Logging JSON instead of plain text"

        Writing one JSON object per line to standard output (structured logging) is a good habit. Cloud Run (and most
        other log collectors) [parses such lines automatically](https://docs.cloud.google.com/run/docs/logging) and
        stores them as a `jsonPayload`, so you can later filter and query on individual fields instead of writing
        regular expressions against free text:

        ```python
        print(json.dumps({"message": "shadow_comparison", "primary_prediction": "rock", "shadow_prediction": "paper"}))
        ```

2. Make the shadow model artificially slow by restarting it with an extra 300 ms of latency:

    ```bash
    EXTRA_LATENCY_MS=300 docker compose -f compose.deployment.yaml up -d api-b
    ```

    Start your proxy on port 8000 (`uv run uvicorn shadow_proxy:app --port 8000`) and send traffic through it with
    `uv run python user_traffic.py data/rps/test --n-requests 1000`. What happens to the latency the user sees?

3. Change your proxy so that the shadow request is sent as a *fire-and-forget* background task, such that the user
    only waits for the primary model. Measure the user latency again.

    ??? tip "Fire-and-forget in asyncio"

        `#!python asyncio.create_task(...)` schedules a coroutine to run in the background. The event loop only keeps a
        *weak* reference to tasks, so a task that you do not keep a reference to
        [may be garbage collected before it finishes](https://docs.python.org/3/library/asyncio-task.html#asyncio.create_task).
        The recommended pattern is to store the tasks in a set and remove them when they are done:

        ```python
        background_tasks = set()

        task = asyncio.create_task(call_shadow(body))
        background_tasks.add(task)
        task.add_done_callback(background_tasks.discard)
        ```

    ??? success "Solution"

        The solution below implements both modes, selected with the `SHADOW_MODE` environment variable. Start it with

        ```bash
        SHADOW_MODE=sync uv run uvicorn shadow_proxy:app --port 8000   # naive version
        SHADOW_MODE=async uv run uvicorn shadow_proxy:app --port 8000  # fire-and-forget
        ```

        In our runs (1000 requests, 20 concurrent users, everything on one laptop) the users of the naive proxy had a
        median latency of about 325 ms: they pay for every millisecond the shadow model spends, which defeats the
        purpose of a shadow deployment. With fire-and-forget the median dropped to about 105 ms. Your numbers depend on
        your machine.

        ```python linenums="1" title="shadow_proxy.py"
        --8<-- "s8_monitoring/exercise_files/monitoring_stack/shadow_proxy.py"
        ```

4. Fire-and-forget removed the waiting, but compare the latency with what users see when they call the primary
    directly (`--url http://localhost:8001`). In our runs that was a median of about 40 ms, so even the fire-and-forget
    proxy is clearly slower. Look at `shadow_log.jsonl` (or the output of the analysis script in the next exercise):
    what is the latency and the error rate of the shadow? Why does a slow shadow still hurt the users, and what can you
    do about it?

    ??? success "Solution"

        The slow shadow cannot keep up with the traffic. Its requests queue up, its latency grows to seconds and some of
        its calls time out. Every queued shadow call still holds memory, connections and CPU in the proxy, and on a
        laptop the two model containers also compete for the same CPU. Mirroring traffic doubles the load, and that
        load has to go somewhere. The solution contains three common remedies:

        * Give the shadow its own connection pool (a *bulkhead*), so a slow shadow cannot use up the connections the
            primary needs.
        * Mirror only a share of the requests. With `SHADOW_SAMPLE_RATE=0.2` the users in our runs were back at a
            median of about 41 ms, and the shadow kept up without errors.
        * Run the shadow on its own machines, so it never competes with the primary for resources.

5. The solution does not log the uploaded image, only a hash of it. Why could it be a bad idea to log every input in
    a shadow deployment?

    ??? success "Solution"

        Production inputs can contain personal or sensitive data (photos of people's hands can show faces, rooms or
        rings), and storing them in logs may violate privacy regulations such as GDPR or your company's data policies.
        Logging every input also produces a very large volume of logs, which costs money to store and query. If you
        need the inputs for later analysis (for example, to label the cases where the models disagree), store them in a
        dedicated, access controlled location with a retention policy, like the production window from Data drifting,
        or sample only a fraction of them.

6. Restart the shadow without extra latency (`docker compose -f compose.deployment.yaml up -d api-b`), delete
    `shadow_log.jsonl` and send a thousand requests from the RPS test set through your proxy. Then write a script
    `shadow_analysis.py` that reads the comparison log and reports

    * the agreement rate between the primary and the shadow model,
    * the error rate of the shadow model,
    * the p50 and p95 latency of both models,
    * a *disagreement matrix* that counts how often the primary predicted class `i` while the shadow predicted class
        `j`.

    ??? success "Solution"

        ```python linenums="1" title="shadow_analysis.py"
        --8<-- "s8_monitoring/exercise_files/monitoring_stack/shadow_analysis.py"
        ```

        Running `uv run python shadow_analysis.py shadow_log.jsonl --plot shadow_analysis.png` should produce a figure
        like the one below. In our run the two models agreed on 91% of the test images. Almost all disagreements are
        images that the live model calls *rock* and the candidate calls *scissors* or *paper*, or that the live model
        calls *scissors* and the candidate *paper*. These are good images to inspect by hand. If you send your own
        photos through the proxy instead, the agreement drops: in our run it fell to 32%, and the matrix had a single
        non-empty row, because the live model predicted *rock* for every photo.

        <figure markdown>
        ![Image](figures/deployment_testing_shadow_analysis.png){ width="800" }
        </figure>

7. Based on the analysis, can you conclude that the shadow model is better than the primary model? What would you
    need to answer that question?

    ??? success "Solution"

        No. A shadow deployment tells us how often and where the two models disagree, and whether the candidate is
        fast and stable enough. It does not tell us which of them is right. To know which model is more accurate we
        need ground truth labels. In some applications these arrive later (a user corrects a prediction, a transaction
        turns out to be fraudulent), and they can be joined with the shadow logs. Otherwise, a common approach is to
        label a sample of the disagreements by hand, for example in Label Studio as in Closing the loop. If the change
        is supposed to affect user behavior, the candidate has to be shown to users, which is where canary deployments
        and A/B tests come in.

8. (Optional) Deploy the two model versions and your shadow proxy to Cloud Run as three separate services, with the
    images you pushed in the setup:

    ```bash
    gcloud run deploy model-v1 --image=$REGISTRY/classifier-api-versions:v1 --region=$REGION \
        --set-env-vars=MODEL_CHECKPOINT=models/v1.pth --memory=1Gi --allow-unauthenticated
    gcloud run deploy model-v2 --image=$REGISTRY/classifier-api-versions:v1 --region=$REGION \
        --set-env-vars=MODEL_CHECKPOINT=models/v2.pth --memory=1Gi --allow-unauthenticated
    gcloud run deploy shadow-proxy --image=$REGISTRY/traffic-proxy:v1 --region=$REGION --allow-unauthenticated \
        --set-env-vars=APP=shadow_proxy,PRIMARY_URL=<url of model-v1>,SHADOW_URL=<url of model-v2>
    ```

    Send traffic to the proxy with `user_traffic.py --url <url of shadow-proxy> --concurrency 4`. Afterwards, export the
    comparison logs from Cloud Logging (they take up to a minute to show up) and analyze them with your script:

    ```bash
    gcloud logging read \
        'resource.labels.service_name="shadow-proxy" AND jsonPayload.message="shadow_comparison"' \
        --limit 5000 --format json > shadow_results.json
    uv run python shadow_analysis.py shadow_results.json
    ```

---

## Canary deployment

A shadow deployment tells us that the candidate works, but users never interact with it. The next step is to let a
small share of real users receive the candidate. This is a **canary deployment**, named after the canaries that miners
took into coal mines: if the canary got sick, the miners knew there was a problem before it affected them. Likewise, if
something is wrong with the candidate, only the small share of users routed to the canary is affected.

<figure markdown>
![Image](figures/deployment_testing_canary.svg){ width="800" }
<figcaption>
A canary deployment gradually moves traffic from version 1 to version 2: (A) all users are on version 1, (B) a few
users are routed to version 2, (C) most users are routed to version 2, and (D) all users are on version 2.
<a href="https://web.archive.org/web/20240428093229/https://cloud.google.com/architecture/application-deployment-and-testing-strategies">
Image credit </a>
</figcaption>
</figure>

A canary rollout typically looks like this:

1. Deploy the candidate next to the live model, without sending traffic to it.
2. Route a small percentage of the traffic (for example 5%) to the candidate.
3. Compare a few metrics of the canary against the live model for a while.
4. If the metrics look good, increase the traffic (for example 5% → 25% → 50% → 100%). If they do not, immediately
    roll back by sending all traffic to the live model.

The [chapter on canarying releases](https://sre.google/workbook/canarying-releases/) in Google's *Site Reliability
Engineering Workbook* has a lot of advice on how to do step 3 well. The main points are:

* Compare against a concurrent control, not against how the system behaved yesterday. Metrics change over time
    (weekday vs. weekend, time of day), so the canary should be compared with the live model serving traffic at the
    same time.
* Use a small number of metrics that reflect what users experience, such as error rate and latency. The chapter
    recommends no more than a dozen, and warns that metrics like CPU usage are often too noisy to be useful.
* Combine relative and absolute checks. If both versions get worse at the same time (because of a shared dependency),
    a pure comparison would not catch it, so also check against your service level objectives.
* Run only one canary at a time, otherwise you cannot tell which change caused a problem.

Conditions that must hold for the rollout to continue are called **guardrails**. For ML models, typical
guardrails are the error rate, the p95 or p99 latency (averages hide the slow requests that users complain about),
and properties of the predictions themselves, such as the share of each predicted class or the mean confidence. A
sudden shift in these can reveal problems like a preprocessing bug long before any labels arrive.

We already collect these signals: the API from System monitoring exposes a request counter by predicted class, a
latency histogram and an error counter. Prometheus only needs to tell the two versions apart. Locally,
`prometheus.deployment.yml` scrapes them as two targets and labels their series with `variant="stable"` (version a)
and `variant="canary"` (version b).

### ❔ Exercises

1. Look at the file `router.py`. It is a small FastAPI application that forwards each request to one of two backends
    (`BACKEND_A` and `BACKEND_B`) according to some weights, which can be read and changed with `GET` and `PUT` on
    `/admin/weights`. Start the router:

    ```bash
    uv run uvicorn router:app --port 8000
    ```

    set the traffic split to 90/10 with

    ```bash
    curl -X PUT localhost:8000/admin/weights -H "Content-Type: application/json" -d '{"a": 90, "b": 10}'
    ```

    and send some traffic through the router with `user_traffic.py`. Open Prometheus on <http://localhost:9090> and
    check with a query that roughly 10% of the requests end up at the canary.

    ??? success "Solution"

        ```promql
        sum by (variant) (increase(predict_requests_total[5m]))
        ```

        gives the number of answered requests per variant over the last five minutes. Dividing by the total gives the
        share:

        ```promql
        sum by (variant) (rate(predict_requests_total[5m])) / scalar(sum(rate(predict_requests_total[5m])))
        ```

    ??? example "Router implementation"

        The A/B testing section returns to how the router assigns users to backends.

        ```python linenums="1" title="router.py"
        --8<-- "s8_monitoring/exercise_files/monitoring_stack/router.py"
        ```

2. Write PromQL queries for the error rate and the p95 latency of each variant. Remember that the error counter counts
    the failed requests and the request counter only the answered ones.

    ??? success "Solution"

        ```promql
        sum by (variant) (rate(predict_errors_total[1m]))
          / (sum by (variant) (rate(predict_errors_total[1m])) + sum by (variant) (rate(predict_requests_total[1m])))
        ```

        ```promql
        histogram_quantile(0.95, sum by (variant, le) (rate(predict_latency_seconds_bucket[1m])))
        ```

3. Write a script `canary_rollout.py` that automates the rollout. The script should go through the steps
    `[5, 25, 50]` and, for each step:

    1. Set the traffic split on the router.
    2. Send a batch of probe requests through the router, and wait for Prometheus to scrape both versions.
    3. Read from Prometheus what happened during the step and check two guardrails: the canary error rate must not be
        more than 1 percentage point higher than the stable version, and the canary p95 latency must not be more than
        1.5 times the stable p95 latency.
    4. If a guardrail is violated, immediately send all traffic back to the stable version, print why, and exit with
        a non-zero exit code (so that a CI pipeline running the script would fail).

    If all steps pass, promote the canary to 100% of the traffic. Why should the 100% step not be measured like the
    others?

    ??? success "Solution"

        At 100% the stable version gets no traffic, so there is no concurrent control to compare with. We would have to
        compare the canary under full load with the stable version as it was measured earlier under part of the load,
        which is what the SRE advice above warns against. Every measured step should have both versions serving traffic
        at the same time. The 100% step is the promotion that follows when all of them passed.

    ??? tip "Reading one step from Prometheus"

        A query like `rate(...[1m])` averages over a fixed window, which mixes the traffic of neighbouring steps. To get
        what happened during one step, read the raw counters with an instant query
        (`sum by (variant) (predict_requests_total)`) before and after the step, and take the difference. For the p95,
        do the same with the histogram buckets, `sum by (variant, le) (predict_latency_seconds_bucket)`. Prometheus has
        an HTTP API for this: `GET /api/v1/query?query=<PromQL>`.

    ??? success "Solution"

        The solution is built around a small `TrafficBackend` interface with two implementations: one that talks to our
        local router and one that uses `gcloud` to update the traffic split on Cloud Run. The guardrails come from
        Prometheus in both cases, so the rollout logic is the same wherever the model is deployed.

        ```python linenums="1" title="canary_rollout.py"
        --8<-- "s8_monitoring/exercise_files/monitoring_stack/canary_rollout.py"
        ```

4. Run your rollout script against the healthy candidate. Then restart it with a 5% failure rate, simulating a model
    that crashes on some inputs:

    ```bash
    FAILURE_RATE=0.05 docker compose -f compose.deployment.yaml up -d api-b
    ```

    and run the rollout script again. At which step is the rollout stopped, and how many users were affected by the
    bad version? You can try the same with `EXTRA_LATENCY_MS=300` instead of `FAILURE_RATE`.

    ??? success "Solution"

        Running the solution with `--plot canary_rollout.png` produces figures like the ones below. With the healthy
        model, the canary passes all guardrails and is promoted to 100%. With the faulty model, the error rate of the
        canary jumps above the guardrail and the rollout is rolled back at one of the first steps. In most of our runs
        that was the 5% step, where the canary got only around 15 to 20 of the 400 probe requests and one or two of
        them failed. In the run in the figure, none of those few requests failed, and the canary was only caught at 25%.
        With 300 ms of extra latency, the canary's p95 went from about 25 ms to almost 500 ms and it was rolled back at
        5%.

        <figure markdown>
        ![Image](figures/deployment_testing_canary_success.png){ width="800" }
        ![Image](figures/deployment_testing_canary_rollback.png){ width="800" }
        <figcaption>
        Top: a healthy canary is promoted to 100%. Bottom: a canary with a 5% failure rate is rolled back.
        </figcaption>
        </figure>

        The solution gives the latency guardrail a small absolute slack (`--latency-slack-ms`). When latencies are only
        a few tens of milliseconds, the p95 of a few hundred requests is so noisy that a pure ratio would sometimes roll
        back a healthy canary. For the same reason `faulty_api.py` runs one prediction when it starts: the first forward
        pass of a fresh container is much slower than the rest, and with only a handful of canary requests, that one
        slow answer was enough to fail the latency guardrail. A step where Prometheus saw no requests from a version
        also counts as a failure, because a canary nobody measured must not be promoted. (We found this when an API
        without metrics was "promoted" through every step.) The canary gets few requests at the 5% step, so whether a
        failure rate of a few percent is caught there or only at a later step is mostly luck. This is the trade-off of
        canary deployments: the fewer users we expose, the less we can conclude from what we observe.

5. Our guardrails only look at error rate and latency. Run the rollout once more with a healthy candidate, probe it
    with your own photos (`--probe-images photos/holdout`), and compare the share of each predicted class per variant in
    Prometheus. Write down at least two ML-specific guardrails you could add to the rollout script, and how you would
    compute them without labels.

    ??? success "Solution"

        On your photos the stable version predicts *rock* for nearly every request, while the canary spreads its
        predictions over all three classes. Here the difference is the improvement we wanted, but the same signal
        catches a broken candidate. A few possibilities:

        * Share of each predicted class: compare the share of each class from the canary with the stable version, for
            example with a chi-squared test or the total variation distance, using
            `sum by (variant, predicted_class) (predict_requests_total)`. A preprocessing bug (for example, images that
            are suddenly not scaled to [0, 1]) typically makes a model predict the same class for almost everything.
        * Confidence: compare the mean confidence of the two versions. Be careful with this one: in our real-photo
            check the CGI-trained model was *more* confident on the photos it got wrong than on the test set.
        * Input validation failures: the share of requests that fail validation, `predict_errors_total` with the
            reasons `empty` and `not_an_image`.
        * Delayed feedback: if some labels arrive later (users correcting predictions), the accuracy on those can be
            used as a guardrail in later, longer running steps.

        Several of these are the data and model layer signals from [Data drifting](data_drifting.md).

6. (Optional) Do a canary deployment on Cloud Run. Cloud Run keeps every deployment as an immutable *revision* and
    lets you [split traffic between revisions](https://docs.cloud.google.com/run/docs/rollouts-rollbacks-traffic-migration).
    We use a new service, `classifier-canary`, so that the `classifier-api` service from System monitoring stays as it
    is. With the image you pushed in the setup:

    1. deploy the live model as one instance (as in System monitoring), and give the revision a **tag**. A tag gives
        the revision its own URL, which `gcloud` prints and which looks like
        `https://stable---classifier-canary-<hash>.a.run.app`. It always reaches that revision, however the traffic is
        split:

        ```bash
        gcloud run deploy classifier-canary --image=$REGISTRY/classifier-api-versions:v1 --region=$REGION \
            --set-env-vars=MODEL_CHECKPOINT=models/v1.pth \
            --min-instances=1 --max-instances=1 --no-cpu-throttling --memory=1Gi \
            --tag=stable --allow-unauthenticated
        ```

    2. deploy the candidate *without sending any traffic to it*, with the tag `canary`:

        ```bash
        gcloud run deploy classifier-canary --image=$REGISTRY/classifier-api-versions:v1 --region=$REGION \
            --set-env-vars=MODEL_CHECKPOINT=models/v2.pth \
            --min-instances=1 --max-instances=1 --no-cpu-throttling --memory=1Gi \
            --no-traffic --tag=canary
        ```

    3. fill in the two tag URLs in `prometheus.canary.cloud.yml`, copy it to your monitoring VM and let Prometheus use
        it instead of `prometheus.cloud.yml`:

        ```bash
        gcloud compute scp --zone=$ZONE prometheus.canary.cloud.yml monitoring-vm:~/monitoring_stack/
        gcloud compute ssh monitoring-vm --zone=$ZONE
        cd ~/monitoring_stack
        PROMETHEUS_CONFIG=./prometheus.canary.cloud.yml docker compose up -d --force-recreate prometheus
        ```

        Then log out and open the SSH tunnel on your laptop, as in System monitoring. It uses port 9090, so stop the
        local stack first (`docker compose -f compose.deployment.yaml down`).

    4. send 10% of the traffic to the canary, check the metrics, and increase or roll back as needed:

        ```bash
        gcloud run services update-traffic classifier-canary --region=$REGION --to-tags canary=10             # start
        gcloud run services update-traffic classifier-canary --region=$REGION --to-tags canary=100            # promote
        gcloud run services update-traffic classifier-canary --region=$REGION --to-tags stable=100,canary=0   # roll back
        ```

        The rollback names both tags. `--to-tags canary=0` on its own fails once the canary serves all the traffic,
        because Cloud Run will not leave traffic unassigned and does not guess where it should go.

    5. try running the `canary_rollout.py` script against your service:

        ```bash
        uv run python canary_rollout.py --backend cloudrun --service classifier-canary --region $REGION \
            --scrape-wait 35 --concurrency 4
        ```

        `--scrape-wait 35` covers two of the VM's 15-second scrape intervals. `--concurrency 4` sends fewer probes at
        the same time than locally: each revision is a single instance with one CPU, and with 20 requests in flight
        the version that gets most of the traffic queues them. In our run that made the p95 of the same revision jump
        between 25 ms and 250 ms from one step to the next, and a healthy canary was rolled back on latency. With 4
        requests in flight both versions stayed around 20 ms, the healthy canary was promoted, and a canary with
        `FAILURE_RATE=0.05` was rolled back at 5%. Guardrails have to be tuned to the noise of the system they watch.

    In System monitoring we said that scraping a Cloud Run URL is only correct while the service runs exactly one
    instance. Why does scraping the tag URLs still work during a canary, where two revisions serve the same service?

    ??? success "Solution"

        The service URL sends each request to a revision according to the traffic split, so a scrape of
        `https://classifier-canary-...run.app/metrics` would return the counters of a random revision. A tag URL
        always reaches one specific revision, and each revision runs exactly one instance (min = max = 1 is set per
        revision). Each Prometheus target is therefore one process again, and its counters keep counting up between
        scrapes.

        ```yaml linenums="1" title="prometheus.canary.cloud.yml"
        --8<-- "s8_monitoring/exercise_files/monitoring_stack/prometheus.canary.cloud.yml"
        ```

    When you are done, delete the service, because both revisions keep an instance running. Then point Prometheus on the
    VM back at the API it was monitoring:

    ```bash
    gcloud run services delete classifier-canary --region=$REGION
    gcloud compute ssh monitoring-vm --zone=$ZONE --command \
        "cd ~/monitoring_stack &&
         PROMETHEUS_CONFIG=./prometheus.cloud.yml docker compose up -d --force-recreate prometheus"
    ```

    !!! warning "Canaries on a service you keep"

        Splitting traffic by tag pins the service to those revisions: from then on a plain `gcloud run deploy` creates
        a revision that gets no traffic. To return to normal, make sure the version you want is the newest revision
        (after a rollback it is not), then run `gcloud run services update-traffic <service> --to-latest
        --remove-tags=stable,canary`.

    !!! tip "Managed canary rollouts"

        Writing your own rollout script shows how canary deployments work, but in production you would probably use a
        managed tool. On Google Cloud, [Cloud Deploy](https://docs.cloud.google.com/deploy/docs/deployment-strategies/canary)
        can do canary rollouts to Cloud Run, including running verification jobs between phases and advancing the
        rollout automatically when they pass. On Kubernetes, tools like [Argo Rollouts](https://argoproj.github.io/rollouts/)
        and [Flagger](https://flagger.app/) do the same, and [KServe](https://kserve.github.io/website/docs/model-serving/predictive-inference/rollout-strategies/canary-example)
        supports canary rollouts of models directly.

---

## A/B testing

A canary deployment answers the question "is the candidate safe?". An **A/B test** answers "is the candidate better?".
In an A/B test (also called an *online controlled experiment*) users are randomly split into two groups. Group A gets
the live model (the *control*) and group B gets the candidate (the *treatment*). Because the assignment is random, the
only systematic difference between the two groups is the version they are using, so any difference in our metrics that
is larger than what we would expect by chance can be attributed to the candidate.

<figure markdown>
![Image](figures/deployment_testing_ab_example.png){ width="500" }
<figcaption>
A classic A/B test from web development: does the color of the button affect how many users click it? Users are
randomly split into two groups, and the click rates are compared with a statistical test.
<a href="https://commons.wikimedia.org/wiki/File:A-B_testing_example.png"> Image credit </a>
</figcaption>
</figure>

<figure markdown>
![Image](figures/deployment_testing_ab.svg){ width="500" }
<figcaption>
In an A/B test the load balancer routes users to different versions based on routing rules.
<a href="https://web.archive.org/web/20240428093229/https://cloud.google.com/architecture/application-deployment-and-testing-strategies">
Image credit </a>
</figcaption>
</figure>

For machine learning, A/B tests answer questions that offline evaluation cannot, for example whether a recommendation
model with a better offline score makes users buy more, or whether a more accurate but slower model leads to more
users giving up. A few things need to be right for the result to be trustworthy.

First, randomize on the right unit and keep assignments sticky. We usually want to randomize users instead of requests,
so that the same user always sees the same version. Otherwise a user might get different answers to the same question,
and the measurements of the two groups are no longer independent. Cloud Run's traffic splitting assigns requests
randomly. It supports [session affinity](https://docs.cloud.google.com/run/docs/configuring/session-affinity), but this
is cookie based and best effort, so for a proper A/B test we need to do the assignment ourselves. The standard method
is to hash the user id together with the name of the experiment:

```python
bucket = int(hashlib.sha256(f"{experiment}:{user_id}".encode()).hexdigest(), 16) % 10_000
variant = "b" if bucket < 5_000 else "a"
```

This is deterministic (the same user always ends up in the same bucket), requires no database and works across many
replicas of the router. Including the experiment name gives different experiments independent assignments.

Second, decide on the metric and the sample size before starting. The statistical test depends on the metric. The table
below (adapted from [Wikipedia](https://en.wikipedia.org/wiki/A/B_testing#Common_test_statistics)) lists the most
common choices:

| Assumed distribution | Example case                     | Standard test       | Alternative test |
| -------------------- | -------------------------------- | ------------------- | ---------------- |
| Gaussian             | Average revenue per user         | Welch's t-test      | Student's t-test |
| Binomial             | Click-through rate, accuracy     | Fisher's exact test | Barnard's test   |
| Poisson              | Transactions per paying user     | E-test              | C-test           |
| Multinomial          | Number of each product purchased | Chi-squared test    | G-test           |
| Unknown              | Latency, time to purchase        | Mann-Whitney U test | Gibbs sampling   |

For binomial metrics like accuracy with thousands of samples, the *two-proportion z-test* is a good approximation to
Fisher's exact test and is easy to compute by hand. The number of samples you need depends on three choices that must
be made before the experiment starts:

1. The **significance level** α, the probability of a false positive (typically 0.05).
2. The **power** 1 - β, the probability of detecting a real effect (typically 0.8).
3. The **minimum detectable effect** (MDE), the smallest improvement you care about.

The smaller the improvement you want to detect, the more samples you need. The relationship is quadratic: halving the
MDE requires roughly four times as many samples.

<figure markdown>
![Image](figures/deployment_testing_ab_power_curve.png){ width="600" }
<figcaption>
Required number of samples per group for detecting an improvement in accuracy from a baseline of 92%, as a function
of the minimum detectable effect. The y-axis is logarithmic.
</figcaption>
</figure>

Third, do not stop the experiment as soon as the result looks significant. It is tempting to check the p-value every
day and stop once it drops below 0.05. This is called *peeking*, and it increases the false positive rate a lot, as
explained in Evan Miller's post
[How Not To Run an A/B Test](https://www.evanmiller.org/how-not-to-run-an-ab-test.html). Either fix the sample size in
advance, or use methods designed for continuous monitoring, such as sequential tests.

Finally, check that the split is what you expected. If you configured a 50/50 split but observe 5000 users in group A
and 5300 in group B, something is wrong, for example a bug in the routing or one of the versions crashing more often
so that its requests are never logged. This is called a
[sample ratio mismatch (SRM)](https://en.wikipedia.org/wiki/Sample_ratio_mismatch). A
[study from Microsoft](https://exp-platform.com/Documents/2019_KDDFabijanGupchupFuptaOmhoverVermeerDmitriev.pdf) found
that about 6% of their experiments had an SRM, and the results of such experiments cannot be trusted. An SRM is checked
with a chi-squared test. Because the check should almost never fail, a very low threshold such as p < 0.001 is commonly
used.

### ❔ Exercises

1. Implement the function `assign_variant(user_id: str, experiment: str, weights: dict[str, float]) -> str` that
    deterministically assigns a user to a variant using the hashing trick shown above, but for an arbitrary number of
    variants with arbitrary weights (for example `{"a": 90, "b": 10}`). Write a couple of tests for it:

    * the same user always gets the same variant,
    * over many users, the observed split is close to the configured weights,
    * a weight of 100 for variant `a` always returns `a`,
    * two different experiments assign users independently.

    ??? success "Solution"

        The implementation is part of the router:

        ```python linenums="1" title="router.py"
        --8<-- "s8_monitoring/exercise_files/monitoring_stack/router.py"
        ```

        and the tests could look like this (the file also tests the other solutions of this module):

        ```python linenums="1" title="test_deployment_testing.py"
        --8<-- "s8_monitoring/exercise_files/monitoring_stack/test_deployment_testing.py"
        ```

2. A fellow student suggests using Python's built-in `#!python hash(user_id) % 100` instead of `hashlib`, since it is
    simpler. Try running

    ```bash
    uv run python -c "print(hash('user-42') % 100)"
    ```

    a couple of times. Why would this be a bad choice for assigning users in an A/B test?

    ??? success "Solution"

        Since Python 3.3, the hash of strings is randomized with a salt that is chosen when the Python process starts
        (see [`PYTHONHASHSEED`](https://docs.python.org/3/using/cmdline.html#envvar-PYTHONHASHSEED)), to protect against
        denial-of-service attacks. Every time the router restarts, and on every replica of the router, the same user
        would get a different variant, so assignments would no longer be sticky. Cryptographic hashes like SHA-256
        always give the same result.

3. Make sure the candidate runs without faults (`docker compose -f compose.deployment.yaml up -d api-b`), set the
    router back to a 50/50 split and send the RPS test set through it:

    ```bash
    curl -X PUT localhost:8000/admin/weights -H "Content-Type: application/json" -d '{"a": 50, "b": 50}'
    uv run python user_traffic.py data/rps/test --n-requests 2000 --output ab_test_set.jsonl
    ```

    Check in the log file that every user was always routed to the same variant.

4. Implement the following three functions for analyzing the results of an A/B test:

    * `two_proportion_ztest(successes_a, n_a, successes_b, n_b)` that returns the z-statistic and the two-sided
        p-value of the two-proportion z-test,
    * `required_sample_size(p_baseline, mde, alpha=0.05, power=0.8)` that returns the number of samples needed per
        group,
    * `sample_ratio_mismatch(n_a, n_b, expected=(0.5, 0.5))` that returns the p-value of a chi-squared test for SRM.

    ??? tip "Formulas"

        With `x_a` successes out of `n_a` samples in group A (and similarly for group B), the z-statistic uses the
        pooled success rate of both groups:

        ```python
        p_a, p_b = x_a / n_a, x_b / n_b
        p_pool = (x_a + x_b) / (n_a + n_b)
        z = (p_b - p_a) / sqrt(p_pool * (1 - p_pool) * (1 / n_a + 1 / n_b))
        p_value = 2 * scipy.stats.norm.sf(abs(z))  # two-sided
        ```

        For the sample size per group, with `p1` the baseline success rate and `p2 = p1 + mde`:

        ```python
        z_alpha = scipy.stats.norm.ppf(1 - alpha / 2)
        z_beta = scipy.stats.norm.ppf(power)
        n = (z_alpha + z_beta) ** 2 * (p1 * (1 - p1) + p2 * (1 - p2)) / mde**2
        ```

        For the SRM check, have a look at
        [`scipy.stats.chisquare`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.chisquare.html).

    ??? success "Solution"

        ```python linenums="1" title="ab_analysis.py"
        --8<-- "s8_monitoring/exercise_files/monitoring_stack/ab_analysis.py"
        ```

5. Use your functions to answer the following questions:

    1. After one week, model A has made 9200 correct predictions out of 10000 and model B 9400 out of 10000. Is the
        difference statistically significant?
    2. How many samples per group would you need to detect an improvement in accuracy of 1 percentage point from a
        baseline of 92%?
    3. What would the p-value in question 1 be with the same accuracies, but only 1000 samples per group?

    ??? success "Solution"

        1. Yes. The z-statistic is about 5.5 and the p-value is around 3·10⁻⁸, far below 0.05.
        2. Around 10,900 samples per group (with α = 0.05 and a power of 0.8).
        3. With 1000 samples per group the z-statistic drops to about 1.75 and the p-value to about 0.08, so the
            same 2 percentage point difference would not be significant. The size of the effect is the same, but there
            is much more uncertainty about it.

6. Analyze the log file from exercise 3 with your functions. Always start with the SRM check, and only look at the
    accuracy difference if it passes. Is the candidate significantly better than the live model? Then repeat exercise 3
    with your own photos (`photos/holdout`, output `ab_photos.jsonl`) and analyze that log too.

    ??? success "Solution"

        Running `uv run python ab_analysis.py ab_test_set.jsonl` gave us

        ```txt
        Assigned units: a=242, b=254  (SRM p-value 0.5900)
        Samples: a=999, b=1001
        Accuracy a: 0.8929   b: 0.9331
        Difference: +0.0402  95% CI [+0.0155, +0.0648]
        z = 3.187, p-value = 0.00144 -> significant at 5%
        ```

        The SRM check passes, and on the test set the candidate is significantly better, by about 4 percentage points.
        On our photos the same users and the same split gave

        ```txt
        Accuracy a: 0.3443   b: 0.9341
        Difference: +0.5897  95% CI [+0.5565, +0.6230]
        z = 27.464, p-value = 0.00000 -> significant at 5%
        ```

        which is a completely different size of effect. The traffic an A/B test sees decides what it finds, which is why
        A/B tests run on real production traffic and not on a test set. (Our photo traffic sends the same 45 photos many
        times, so its confidence interval is too narrow: the requests are not independent samples. Real users send new
        images.)

        The SRM check is done on the number of users in each group, not on the number of requests. Users are the unit
        we randomize, and because some users send many more requests than others, the number of requests per group can
        deviate from 50/50 far more than chance would suggest, even when the assignment works.

7. Check that peeking is a problem with a simulation of many *A/A tests*: experiments where both variants are
    identical (for example, both have a true accuracy of 92%). For each simulated experiment, compute the p-value every
    100 samples, up to 10000 samples per group. Compare the fraction of experiments that are (wrongly) declared
    significant when

    1. testing only once, at the end of the experiment,
    2. stopping as soon as any of the intermediate p-values is below 0.05.

    ??? success "Solution"

        ```python linenums="1" title="ab_peeking_simulation.py"
        --8<-- "s8_monitoring/exercise_files/monitoring_stack/ab_peeking_simulation.py"
        ```

        Testing once at the end gives a false positive rate of 5%, as expected with α = 0.05. Stopping at the first
        significant p-value gives a false positive rate of almost 40%, even though there is no difference between the
        two variants.

        <figure markdown>
        ![Image](figures/deployment_testing_ab_peeking.png){ width="800" }
        </figure>

8. (Optional) Run an A/B test on Cloud Run. Deploy the router as its own Cloud Run service, from the same image as the
    shadow proxy, with the `BACKEND_A` and `BACKEND_B` environment variables pointing to the URLs of the two model
    versions (for example the two services from the shadow exercise):

    ```bash
    gcloud run deploy ab-router --image=$REGISTRY/traffic-proxy:v1 --region=$REGION --allow-unauthenticated \
        --max-instances=1 --set-env-vars=APP=router,BACKEND_A=<url of model-v1>,BACKEND_B=<url of model-v2>
    ```

    Send traffic through it with `user_traffic.py`, analyze the log with `ab_analysis.py`, and export the assignment
    logs from Cloud Logging by filtering on `jsonPayload.message="ab_assignment"`. Check in the export that no user
    was routed to both variants. Why is the router deployed with `--max-instances=1`, and would the assignment still
    be sticky without it?

    ??? success "Solution"

        The weights live in the memory of the router process. If Cloud Run scales the router to several instances, a
        `PUT /admin/weights` reaches only one of them, and the instances split the traffic differently. The assignment
        itself would still be sticky: it is a hash of the user id and the experiment name, so every instance assigns a
        user to the same variant without sharing any state. A production router would keep the weights in a shared
        place, such as a config service or an environment variable that is changed with a new revision.

When you are done, stop everything with `docker compose -f compose.deployment.yaml down`. If you did the optional Cloud
Run exercises, also delete the services you created (`model-v1`, `model-v2`, `shadow-proxy`, `classifier-canary` and
`ab-router`) with `gcloud run services delete <service> --region=$REGION`. Keep `classifier-api` and the VM: they belong
to the other modules of this session, and System monitoring shows how to
[stop what is billed](monitoring.md).

---

## Choosing a strategy

The figure below summarizes when to use which strategy. They are not mutually exclusive: a rollout of a new model often
goes through all of them.

```mermaid
flowchart TD
    Q1{Can any user be exposed<br/>to the candidate yet?}
    Q1 -->|No, we first need to know if it<br/>works on real traffic| S[Shadow deployment]
    Q1 -->|Yes| Q2{What is the question?}
    Q2 -->|Is it safe? Does it break<br/>anything in production?| C[Canary deployment]
    Q2 -->|Is it better? Does it improve<br/>a user or business metric?| AB[A/B test]
    Q2 -->|Neither, we just want a fast<br/>switch with instant rollback| BG[Blue/green deployment]
```

|                      | Shadow                           | Canary                  | A/B test                          |
| -------------------- | -------------------------------- | ----------------------- | --------------------------------- |
| Question answered    | Does it work on production data? | Is it safe to roll out? | Is it better?                     |
| Users exposed        | None                             | Small, growing share    | A fixed share (often 50%)         |
| Unit of assignment   | Every request is mirrored        | Usually requests        | Usually users (sticky)            |
| Typical duration     | Hours to days                    | Minutes to hours        | Days to weeks                     |
| Decision based on    | Agreement, errors, latency       | Guardrail metrics       | Statistical test on target metric |
| Main cost            | Running two full versions        | Good monitoring         | Large sample sizes                |

---

## Beyond the basics

A few related ideas are worth knowing by name. They are not covered by the exercises.

In a [blue/green deployment](https://martinfowler.com/bliki/BlueGreenDeployment.html) two complete environments run
side by side: *blue* (the live version) and *green* (the new version). Green is tested in isolation, and then all
traffic is switched over at once. Rolling back means switching back. On Cloud Run this is the canary exercise without
the intermediate steps: deploy with `--no-traffic --tag green`, test the tag URL, then
`gcloud run services update-traffic <service> --to-tags green=100`.

A [feature flag](https://martinfowler.com/articles/feature-toggles.html) moves the decision of which version a user
gets from the infrastructure into the application code, so both models can live in the same deployment and be switched
at runtime without redeploying. A flag service does what `assign_variant` does: it hashes the user id. Open source
options include [Unleash](https://www.getunleash.io/) and [GrowthBook](https://www.growthbook.io/) (which also does the
statistical analysis of A/B tests), and [OpenFeature](https://openfeature.dev/) is a vendor-neutral standard API for
them.

A classic A/B test keeps sending a fixed share of the traffic to each variant, even once it is clear that one of them
is worse. [Multi-armed bandit](https://en.wikipedia.org/wiki/Multi-armed_bandit) algorithms such as epsilon-greedy and
Thompson sampling instead shift traffic towards the best variant while it runs, which loses fewer successes along the
way. The drawback is that they do not give a clean statistical answer to how much better one variant is. Bandits are
therefore popular for recommendations and ads, and A/B tests are preferred when the decision needs to be well founded.

---

## 🧠 Knowledge check

1. In this module we used a router that we wrote ourselves for canary deployments and A/B tests, while Cloud Run also
    has built-in traffic splitting. What is the most important limitation of Cloud Run's traffic splitting for an A/B
    test, and why does it matter less for a canary deployment?

    ??? success "Solution"

        Cloud Run assigns each *request* randomly to a revision (session affinity only makes this sticky on a best
        effort basis), so the same user can see both versions. In an A/B test this breaks the independence between the
        two groups and makes it impossible to measure user-level metrics like retention. A canary deployment aims to
        detect technical problems (errors, latency), which can be measured per request, so random per-request
        assignment is usually fine.

2. Your company's checkout service calls your fraud detection model, and you want to shadow test a new version of the
    model. The model returns a fraud score, and if the score is high, the service automatically blocks the customer's
    credit card. What do you need to be careful about?

    ??? success "Solution"

        Side effects. The shadow model's score must only be logged, and must never trigger blocking of a card. If the
        blocking happens inside the model service itself (instead of in the calling service), the shadow version
        needs to have this action disabled or stubbed out.

3. Your A/B test shows that model B has an accuracy of 93.5% and model A 93.0% after 500 samples each. Your manager
    asks if you can deploy model B. What do you answer?

    ??? success "Solution"

        Not yet. With 500 samples per group, the two-proportion z-test gives a p-value of about 0.75, so the
        difference is far from significant. Detecting a difference of 0.5 percentage points at 80% power would require
        around 40,000 samples per group. Decide on the minimum detectable effect, compute the required sample size
        before continuing, and make a decision once that sample size has been reached. If such a small improvement does
        not matter, the test can instead be used to check that model B is not worse than model A.

4. You configured your router to split traffic 50/50 between two model versions. After a day, the logs contain 10,000
    requests from version A and 9,600 from version B. Version B has a much higher accuracy. What should you do?

    ??? success "Solution"

        Run an SRM check first. A chi-squared test of 10,000 vs. 9,600 against an expected 50/50 split gives a p-value
        of about 0.004, which points to a sample ratio mismatch. A common cause is that version B fails on some
        requests, which are then never logged, so the requests it fails on (likely the hard ones) are missing from its
        accuracy calculation. The accuracy comparison cannot be trusted until the cause of the mismatch has been found.

5. Closing the loop already compares the candidate with the live model on a holdout set before promoting it. Why
    would you still put a deployment test after that gate?

    ??? success "Solution"

        The holdout gate is offline: it says the candidate is better on a fixed set of photos. It cannot say how the
        candidate behaves on the images real users send tomorrow, whether it is fast and stable under real load, or
        whether it breaks something the holdout set does not cover (a different image size, a preprocessing difference
        in the serving image). A shadow deployment or a canary checks those things with little or no risk to users, and
        shows whether the candidate that passed the gate also works in production.

6. Fill out the following table for the three strategies covered in this module:

    | Pattern           | Zero downtime | Real traffic | Conditional release | Rollback | Users exposed |
    | ----------------- | ------------- | ------------ | ------------------- | -------- | ------------- |
    | A/B testing       |               |              |                     |          |               |
    | Canary deployment |               |              |                     |          |               |
    | Shadow deployment |               |              |                     |          |               |

    ??? success "Solution"

        | Pattern           | Zero downtime | Real traffic | Conditional release | Rollback | Users exposed        |
        | ----------------- | ------------- | ------------ | ------------------- | -------- | -------------------- |
        | A/B testing       | ✓             | ✓            | ✓                   | Fast     | Treatment group      |
        | Canary deployment | ✓             | ✓            | ✗                   | Fast     | Small, growing share |
        | Shadow deployment | ✓             | ✓            | ✗                   | N/A      | None                 |

This ends the module on deployment testing. For more on A/B testing, see the book
[Trustworthy Online Controlled Experiments](https://experimentguide.com/) by Kohavi, Tang and Xu, who ran the
experimentation platforms at Microsoft, Google and LinkedIn.
