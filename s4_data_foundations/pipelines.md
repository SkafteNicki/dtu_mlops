![Logo](../figures/icons/prefect.png){ align=right width="130"}

# Pipelines

---

!!! info "Core Module"

Until now you were the one who ran the pipeline: you typed the command, watched it, and noticed when something went
wrong. Later in the course it runs in the cloud, where nobody watches. Then the pipeline itself has to deal with a
download that fails once in a while, stop when the data is bad, and leave a record that tells you afterwards what
happened. It also has to run on a machine that has never seen your project.

In this module you give the pipeline to an **orchestrator**, and then you pack it into a Docker image that builds the
same gold data everywhere.

??? tip "Skipped Validation? Copy these three files"

    [Validation](validation.md) is optional, but the pipeline below needs what it builds. `schemas.py` says what valid
    silver and gold data look like and raises an error if they don't. `rules.py` reads `silver_rules.csv`, a list of
    images to leave out or relabel, which for you starts out empty.

    Run `uv add "pandera[pandas]"`, and create these files in `src/<project_name>/`:

    ??? example "`schemas.py`"

        ```python linenums="1" title="schemas.py"
        --8<-- "s4_data_foundations/exercise_files/schemas.py"
        ```

    ??? example "`rules.py`"

        ```python linenums="1" title="rules.py"
        --8<-- "s4_data_foundations/exercise_files/rules.py"
        ```

    ```txt title="silver_rules.csv"
    --8<-- "s4_data_foundations/exercise_files/silver_rules.csv"
    ```

## What an orchestrator adds

An orchestrator runs the steps of a pipeline and keeps track of them. We use [Prefect](https://docs.prefect.io/), where
you mark ordinary Python functions: a step is a **task**, and the function that calls the steps is a **flow**.

```python
from prefect import flow, task


@task(retries=3, retry_delay_seconds=10)
def download() -> str: ...


@task
def count_words(text: str) -> int: ...


@flow(log_prints=True)  # what the functions print ends up in the log
def pipeline() -> None:
    print(count_words(download()))
```

You call a flow like any other function. Prefect gives every run a name, logs when each task starts and how it ends, and
repeats a task that failed if you asked for that. If a task fails for good, its error stops the flow, as in normal
Python. [Airflow](https://airflow.apache.org/), [Dagster](https://dagster.io/) and [Kedro](https://kedro.org/) are
well-known alternatives.

We split our pipeline into two flows, and later run the second one in a container:

<figure markdown>
![The two flows and the image](../figures/pipeline_flows_light.svg#only-light){ width="1000" }
![The two flows and the image](../figures/pipeline_flows_dark.svg#only-dark){ width="1000" }
<figcaption> The tasks of the two flows, and where the image with the build flow runs. </figcaption>
</figure>

### ❔ Exercises

1. Add Prefect to your project:

    ```bash
    uv add "prefect>=3.9.6,<4"
    ```

    Then create `src/<project_name>/pipeline.py` with the two flows of the figure, and with a command for each of them.
    `layers.py` stays as it is, without any Prefect in it. A few hints:

    * `task` also works on a function that already exists: `save_gold = task(layers.save_gold)`.
    * To compare the inputs of a task with earlier runs, Prefect computes a hash of them, and ours are whole datasets.
        Turn that off with `cache_policy=NO_CACHE`, from `prefect.cache_policies`.
    * For now, `check_silver` is a task that returns `validate_silver(apply_rules(silver, read_rules()))`, and no task
        has retries.
    * `@app.command()` from typer can be put on top of `@flow(log_prints=True)`. Create the app with
        `typer.Typer(pretty_exceptions_enable=False)`, because Prefect logs the errors already.

    ??? success "Solution"

        The retries in this file come in exercise 3, and the `try` in `check_silver` in exercise 4.

        ```python linenums="1" title="pipeline.py"
        --8<-- "s4_data_foundations/exercise_files/pipeline.py:tasks"


        --8<-- "s4_data_foundations/exercise_files/pipeline.py:check_silver"


        --8<-- "s4_data_foundations/exercise_files/pipeline.py:flows"
        ```

2. Commit, and run both flows. Use the same `--download-dir` as in
    [Data layers and versioning](data_layers.md).

    ```bash
    git add pyproject.toml uv.lock src/
    git commit -m "Run the pipeline with Prefect"
    uv run src/<project_name>/pipeline.py land --download-dir data/raw
    uv run --env-file .env src/<project_name>/pipeline.py build
    ```

    From now on, use these commands and not the ones in `layers.py`. Is there a new version of gold? And why do we
    need two flows?

    ??? success "Solution"

        We left out the lines of W&B:

        ```txt
        INFO    | prefect - Starting temporary server on http://127.0.0.1:8663
        INFO    | Flow run 'jumping-dragon' - Beginning flow run 'jumping-dragon' for flow 'build'
        INFO    | Task run 'load_batch-147' - Finished in state Completed()
        INFO    | Task run 'load_batch-dfe' - Finished in state Completed()
        INFO    | Task run 'build_silver-714' - Finished in state Completed()
        INFO    | Task run 'check_silver-cf2' - Finished in state Completed()
        INFO    | Task run 'save_silver-6b9' - Finished in state Completed()
        INFO    | Task run 'build_gold-6f9' - Finished in state Completed()
        INFO    | Task run 'check_gold-dc3' - Finished in state Completed()
        INFO    | Task run 'save_gold-97f' - Finished in state Completed()
        INFO    | Flow run 'jumping-dragon' - silver: 2520 rows, gold: {'train': 2010, 'val': 259, 'test': 251}
        INFO    | Task run 'log_artifacts-286' - rps-gold:v2 71d91f7a85652188d956e1d663fd0bf6
        INFO    | Task run 'log_artifacts-286' - Finished in state Completed()
        INFO    | Flow run 'jumping-dragon' - Finished in state Completed()
        ```

        There is no new version: the same functions made the same data, so you get the version and the digest you had
        before. Ours is `v2` because we corrected some labels in Validation. If you skipped that, it is `v1`.

        `build` only needs what is in bronze. It can run as often as you like, on any machine that can read the data
        root, and it does not matter if the Hugging Face Hub is down. New data does not always come from the Hub
        either: `batch-001` got its labels from Label Studio, and later in the course photos arrive from your deployed
        model.

    !!! note "The temporary server"

        Prefect keeps its records in a server. If none is running, it starts one for the length of the run, which
        takes 5 to 20 seconds. That server sometimes prints a long traceback of its own, for example one that ends in
        `database is locked`. If your flow run ends in `Completed()`, you can ignore it.

3. Downloads fail now and then. This script runs your `land` flow and makes the first downloads fail, as if the Hub did
    not answer. Save it as `src/<project_name>/flaky.py`:

    ```python linenums="1" title="flaky.py"
    --8<-- "s4_data_foundations/exercise_files/flaky.py"
    ```

    Run it, and see the flow fail at the first error:

    ```bash
    uv run src/<project_name>/flaky.py --fails 2 --download-dir data/raw
    ```

    Then give `download_batches` three retries, after 1, 2 and 4 seconds, and run it again. What happens with
    `--fails 4`? Why is it safe to run this task twice, and why should `check_silver` get no retries?

    ??? success "Solution"

        ```python
        download_batches = task(
            layers.download_batches, cache_policy=NO_CACHE, retries=3, retry_delay_seconds=[1, 2, 4]
        )
        ```

        ```txt
        ... ConnectionError('the Hub does not answer (simulated)') - Retry 1/3 will start 1 second(s) from now
        ... ConnectionError('the Hub does not answer (simulated)') - Retry 2/3 will start 2 second(s) from now
        Finished in state Completed()
        ```

        Three retries are four attempts in total, so with `--fails 4` the flow fails.

        A second download skips the files that are there already, so repeating it does no harm. Think about that before
        you add retries to a task: one that appends rows to a table would add them twice.

        The checks only depend on the data, and the data does not get better by waiting. Retries would only delay the
        error, and make it look like something that sometimes goes away.

4. Now something that must fail. Use the script `make_broken_batch.py` from [Validation](validation.md). It copies your
    bronze to a scratch data root and adds 14 images there, with four things wrong in them.

    ??? example "`make_broken_batch.py`, if you don't have it"

        ```python linenums="1" title="make_broken_batch.py"
        --8<-- "s4_data_foundations/exercise_files/make_broken_batch.py"
        ```

    We call the batch `batch-003`, because the rules you may have written for `batch-002` would repair it:

    === "Linux/Mac"

        ```bash
        uv run make_broken_batch.py --batch batch-003 --target /tmp/rps-broken
        WANDB_MODE=disabled uv run src/<project_name>/pipeline.py build --data-root /tmp/rps-broken
        echo $?  # the exit code
        ```

    === "Windows"

        ```bat
        uv run make_broken_batch.py --batch batch-003
        set WANDB_MODE=disabled
        uv run src/<project_name>/pipeline.py build --data-root %TEMP%\rps-broken
        echo %errorlevel%
        set WANDB_MODE=
        ```

    The flow fails, and the exit code is 1. But can you tell from the log *which images* are wrong? Use `report` from
    `schemas.py` to improve the error message of `check_silver`. The flow must still fail.

    ??? success "Solution"

        pandera's own message only has row numbers, somewhere in more than 400 lines of log. So we raise a new error
        with the report as its message. `from None` leaves the old message out.

        ```python linenums="1" title="pipeline.py"
        --8<-- "s4_data_foundations/exercise_files/pipeline.py:check_silver"
        ```

        ```txt
        ValueError: SilverSchema found 6 problems:
                                              path column                value                               check
        bronze/images/batch-000/scissors01-060.png sha256 bccc4644d9fa6464892d                    field_uniqueness
               bronze/images/batch-003/img-006.png sha256 bccc4644d9fa6464892d                    field_uniqueness
               bronze/images/batch-003/img-011.png  label              missing                        not_nullable
               bronze/images/batch-003/img-008.png  label               lizard isin(['paper', 'rock', 'scissors'])
               bronze/images/batch-003/img-003.png  width              missing                        not_nullable
               bronze/images/batch-003/img-003.png height              missing                        not_nullable
        ```

        `save_silver` and everything after it did not run. Never catch the error without raising another one. The flow
        would then end in `Completed()`, and whoever trains next would not know that the new batch is missing.

        The exit code matters because it is all that other programs look at: a shell script, GitHub Actions, or a job
        in the cloud. An exit code of 0 means that they continue with the next step.

5. (Optional) The records of your runs are still there. Start a server that stays on, open <http://localhost:4200> and
    look at the failed run and at the one with the retries:

    ```bash
    uv run prefect server start
    ```

    If Prefect offers you to switch to its V2 UI, do that. Which task takes the most time?

    <figure markdown>
    ![A failed build in the Prefect UI](../figures/prefect_failed_run.png){ width="800" }
    <figcaption> The build with the broken batch. In the UI, the logs of the run are below this timeline. </figcaption>
    </figure>

    ??? success "Solution"

        In a build that completes, `load_batch` for `batch-000` and `build_gold` take almost all of the time, because
        both decode every image.

        An orchestrator can also start flows at fixed times and on other machines. We don't use that part of Prefect:
        in this course a cloud job starts the flow. Stop the server with ++ctrl+c++.

## The same pipeline in a container

Your pipeline works on your machine, with your Python, your packages and your files. In
[Docker](../s3_reproducibility/docker.md) you put a training script *and its data* into an image. This time the data
stays out. It changes more often than the code, and an image with data in it would be outdated after the next batch.
The image takes the data root as an argument, so that the same image can work on a folder today and on a bucket later.

### ❔ Exercises

1. The image is going to run in the cloud, where the data root starts with `gs://`. fsspec needs one more package for
    that, so add it now:

    ```bash
    uv add gcsfs
    ```

    Then check which PyTorch ends up in the image. The normal PyTorch for Linux comes with several GB of CUDA libraries,
    and our pipeline has no use for a GPU.

    === "Linux/Mac"

        ```bash
        grep "torch-.*%2Bcpu.*x86_64" uv.lock
        ```

    === "Windows"

        ```bat
        findstr "torch-.*%2Bcpu.*x86_64" uv.lock
        ```

    ??? success "Solution"

        You should see the addresses of a few files with `%2Bcpu` in their name, the CPU-only version. They are there
        because of the `pytorch-cpu` index that you added to `pyproject.toml` in
        [Deep Learning Software](../s1_development_environment/deep_learning_software.md). If you see nothing, add the
        index as described there, and run `uv lock`.

2. Write `pipeline.dockerfile` in the root of your project. Start from your `train.dockerfile`:

    * Use a `uv` image with a Python version that `requires-python` in your `pyproject.toml` allows. Otherwise
        `uv` installs another Python in a folder that only `root` can read, and exercise 4 fails.
    * Copy `pyproject.toml`, `uv.lock` and `README.md`, install the packages, and only then copy `src/`. No `data/`.
    * Install with `uv sync --locked --no-dev`. `--locked` stops the build if `uv.lock` does not fit `pyproject.toml`,
        instead of choosing new versions.
    * The entrypoint is `pipeline.py`, and the default command is `build --data-root /data`.
    * Set two things for Prefect and W&B, which you could not know:

        ```dockerfile
        # on a small machine, Prefect's temporary server can need more than the default of 20 seconds to start
        ENV PREFECT_SERVER_EPHEMERAL_STARTUP_TIMEOUT_SECONDS=60
        # Prefect and W&B write temporary files, and /tmp is writable for every user
        ENV HOME=/tmp WANDB_DIR=/tmp
        ```

    Next to it, create `pipeline.dockerfile.dockerignore`. Docker does not even look at the files that it excludes:

    ```txt title="pipeline.dockerfile.dockerignore"
    --8<-- "s4_data_foundations/exercise_files/pipeline.dockerfile.dockerignore"
    ```

    ??? success "Solution"

        ```dockerfile linenums="1" title="pipeline.dockerfile"
        --8<-- "s4_data_foundations/exercise_files/pipeline.dockerfile"
        ```

3. Commit, and build the image. How large is it, and what takes up the space?

    ```bash
    git add pyproject.toml uv.lock pipeline.dockerfile pipeline.dockerfile.dockerignore src/
    git commit -m "Add an image for the pipeline"
    docker build -f pipeline.dockerfile -t pipeline:latest .
    docker images pipeline
    ```

    Then add a rule to `silver_rules.csv` and build the image again. Why is the second build so much faster? Undo the
    change afterwards, and build the image once more, or the next exercise runs with your rule.

    ??? success "Solution"

        `docker images` says 2.4 GB for ours, and 540 MB compressed, which is what a registry stores. PyTorch is the
        largest part, with 800 MB. The first build took 3 minutes.

        The second build only copies `src/` and installs your own project, which takes a few seconds. The packages are
        in an earlier layer, which has not changed. A new rule therefore needs a new image, but hardly any time.

        `label-studio-sdk` is not in the image, because you put it into its own dependency group.

4. Run the container. It needs three things from outside: the data, the W&B key, and the commit, since the git history
    is not in the image.

    === "Linux/Mac"

        ```bash
        docker run --rm --env-file .env -e WANDB_GIT_COMMIT=$(git rev-parse HEAD) \
            --user $(id -u):$(id -g) -v "$(pwd)/data:/data" \
            pipeline:latest build --data-root /data
        ```

        `--user` runs the container as you. Without it, the files that a container writes on Linux belong to `root`, and
        your next `uv run` may not replace them. Leave it out if your Docker is
        [rootless](https://docs.docker.com/engine/security/rootless/): there, root in the container already is you.

    === "Windows"

        ```bat
        for /f %i in ('git rev-parse HEAD') do set COMMIT=%i
        docker run --rm --env-file .env -e WANDB_GIT_COMMIT=%COMMIT% -v "%cd%\data:/data" ^
            pipeline:latest build --data-root /data
        ```

    What would you lose without the commit? And what does the container do with the broken batch in the scratch data
    root?

    ??? success "Solution"

        The log is the same as before, and gold has the same version. This took us 90 seconds, 23 of them for Prefect's
        temporary server.

        Without the commit, W&B knows that gold was built, but not by which code and with which rules. Commit before you
        build the image. Otherwise the image contains other code than the commit you pass on.

        With `-v /tmp/rps-broken:/data` (`%TEMP%\rps-broken` on Windows) and `-e WANDB_MODE=disabled`, the container
        prints the same report, and `docker run` ends with exit code 1.

5. Did both runs really build the same gold? Save this script in the root of your project. It compares the last two
    builds in W&B.

    ```python linenums="1" title="compare_gold.py"
    --8<-- "s4_data_foundations/exercise_files/compare_gold.py"
    ```

    Build once with `uv run` and once with Docker, and compare them:

    ```bash
    uv run --env-file .env compare_gold.py
    ```

    If they are not the same, what could be the reason?

    ??? success "Solution"

        ```txt
        2026-12-30T16:26:58Z, commit 450413f, Linux-7.3.8-1-cachyos-x86_64-with-glibc2.41
            rps-gold:v2 71d91f7a85652188d956e1d663fd0bf6
        2026-12-30T16:25:23Z, commit 450413f, Linux-7.3.8-1-cachyos-x86_64-with-glibc2.44
            rps-gold:v2 71d91f7a85652188d956e1d663fd0bf6
        the same gold
        ```

        The container has another version of the C library (`glibc`), and the gold is the same to the last byte. If
        yours is not, look for what is different: other code or rules, because you changed something after you built
        the image, or another version of a package. That is why we install with `--locked`. If the script says
        `same tensors` for all splits, only the way the files are written differs, and a model will not notice.

6. What do you have to change to run this image on a bucket?

    ??? success "Solution"

        The data root, and the container needs permission to read and write the bucket:

        ```bash
        pipeline:latest build --data-root gs://my-bucket
        ```

        We tried this with a local imitation of Google Cloud Storage, with 1 CPU and 2 GB of memory. The files in gold
        had the same checksums as those on our disk.

## 🧠 Knowledge check

1. A build fails at `check_silver`. Which gold data does the next training run use?

    ??? success "Solution"

        The last one that passed, `rps-gold:latest`. Nothing was saved or logged after the check. That is safe, but also
        easy to miss, so somebody has to notice the failed run.

2. When the data root is a bucket, `load_batch` reads over the network as well. Would you give it retries?

    ??? success "Solution"

        That is reasonable: a request can fail by chance, and reading twice changes nothing. `gcsfs` already repeats
        requests that fail for such a reason, so we left it out.

3. A teammate copies `data/` into the image, so that the pipeline is "completely reproducible". What do you say?

    ??? success "Solution"

        The data is already on record: W&B has the checksum of every file in bronze for each run. With the data inside,
        the image grows with every batch, a new batch needs a new image, and everybody who can pull the image has a copy
        of the data.

4. You add a rule to `silver_rules.csv`, commit it, and start the container again. Gold does not change. Why?

    ??? success "Solution"

        The rules are part of the code, and the image still holds the old ones. Build the image again. The commit that
        you pass with `WANDB_GIT_COMMIT` is even wrong now: it names a commit with a rule that was not used.

That is the module on pipelines, and the end of the day. You can now rebuild gold on any machine that has Docker and can
read your data root, and a build with bad data in it fails. The image comes back twice: when you move the project to
[the cloud](../s6_the_cloud/README.md), it builds the layers in a bucket, and in
[Closing the loop](../s8_monitoring/closing_the_loop.md) it adds photos from your deployed model to the training data.
