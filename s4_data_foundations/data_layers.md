![Logo](../figures/icons/data_layers.png){ align=right width="130"}

# Data layers and versioning

---

!!! info "Core Module"

Until now our dataset has been a folder that we downloaded once. Real projects keep receiving data: a new batch of
images arrives, somebody labels it, and a few old labels turn out to be wrong. After a couple of months of that, can you
still say which images your best model was trained on? And could you build that exact dataset again?

There are two ways to keep that possible. The first is to version the *data*: take a snapshot of the dataset every time
it changes, as git does for code. The second is to version the *pipeline*: keep the original files unchanged forever,
and compute everything else from them with code that is in git. If the code always gives the same output for the same
input, then the original files and a commit hash are enough to rebuild any version of the dataset. We do the second in
this course, because the code has to be versioned anyway and the original files are only stored once.

??? note "Other tools for versioning data"

    [DVC](https://dvc.org/) and [lakeFS](https://lakefs.io/) version the data itself, with commands that mirror git.
    [Delta Lake](https://delta.io/), [Apache Iceberg](https://iceberg.apache.org/) and
    [DuckLake](https://ducklake.select/) are table formats that keep the history of large tables, so you can query a
    table as it was last week. They pay off for big tabular data that many people write to. A few thousand images do not
    need them.

## Bronze, silver and gold

A common way to organize such a pipeline is in three layers:

<figure markdown>
![The three data layers](../figures/data_layers_light.svg#only-light){ width="1000" }
![The three data layers](../figures/data_layers_dark.svg#only-dark){ width="1000" }
<figcaption>
What each layer holds for our dataset, and what versions it. Images by Laurence Moroney (CC BY 2.0).
</figcaption>
</figure>

* **Bronze** holds the data as it arrived. It is *append-only*: new data becomes a new batch folder, and no file is ever
    edited or deleted. A wrong label is corrected later, by code, on the way to silver.
* **Silver** is the cleaned, combined view of all batches: one table with one row per image.
* **Gold** is what the model reads, here tensors of 64x64 images, one file per split.

You may know the same idea under other names. The `data/raw`, `data/interim` and `data/processed` folders of many
project templates are bronze, silver and gold.

The dataset is the Rock-Paper-Scissors data you have used since the
[Deep Learning Software](../s1_development_environment/deep_learning_software.md) module, plus a batch you have not seen
yet: `batch-001` has 150 images and *no labels*. That makes it a **pending batch**, which the pipeline skips until
somebody has labeled it. The test images from the first day stay out of the layers: they show other hands, and we keep
them as an independent check.

Later in the course the layers move to a bucket in the cloud. To make that a change of one argument, the pipeline takes
a **data root** and reads and writes through [fsspec](https://filesystem-spec.readthedocs.io/), a library that gives
local folders and buckets the same interface:

```python
fs, root = fsspec.url_to_fs("data")  # or "gs://my-bucket"
fs.find(f"{root}/bronze/images")     # all files below a folder
fs.exists(f"{root}/bronze/labels/batch-001/labels.csv")
```

### ❔ Exercises

You are going to write one file, `src/<project_name>/layers.py`, in the project you set up in
[Code organization](../s2_organisation_and_version_control/code_structure.md). It lives next to `data.py`, which you
keep.

1. Data does not belong in git. Check whether your project ignores it, and add what is missing to `.gitignore`: `data/`
    for the layers, and `artifacts/` and `wandb/` for what W&B stores locally.

    ```bash
    git check-ignore -v data/bronze artifacts/x wandb/x  # prints one line for each path that is ignored
    ```

2. Add the packages we need, and start `layers.py` with the code below. It holds the settings and the download.

    ```bash
    uv add pandas pyarrow fsspec pillow huggingface_hub
    ```

    ??? example "The start of `layers.py`"

        ```python linenums="1" title="layers.py"
        --8<-- "s4_data_foundations/exercise_files/layers.py:head"
        ```

3. Write `land_batches(download_dir, data_root)`. It copies the downloaded files into bronze:

    * `images/<batch>/*.png` goes to `bronze/images/<batch>/`, and `labels/<batch>/labels.csv` to
        `bronze/labels/<batch>/`.
    * Only files that are not in bronze yet are copied. Running it twice must change nothing. The exception is a
        file with another size than the download: that is the rest of an interrupted copy, so copy it again.
    * All images are copied before any labels. Why does that order matter if the copy is interrupted?

    Then add a `land` command that downloads and lands. Keep the `if __name__ == "__main__":` block at the end of the file
    when you add more code later.

    ??? success "Solution"

        The labels are what turns a pending batch into a labeled one. If they arrive last, a batch with labels always
        has all its images, no matter when the copy stopped.

        ```python linenums="1" title="layers.py"
        --8<-- "s4_data_foundations/exercise_files/layers.py:land"
        ```

        ```python linenums="1" title="layers.py"
        @app.command()
        def land(download_dir: str = "data/rps", data_root: str = "data") -> None:
            """Download the dataset and add what is new to bronze."""
            download_batches(download_dir)
            land_batches(download_dir, data_root)


        if __name__ == "__main__":
            app()
        ```

4. Land the data. Set `--download-dir` to the folder that already holds your Rock-Paper-Scissors images: files that are
    there are not downloaded again. If you all start from an empty folder, the Hugging Face Hub may start refusing
    requests from the university's network.

    ```bash
    uv run src/<project_name>/layers.py land --download-dir data/raw  # or data/rps, or a path to another project
    ```

    Run it a second time as well. What is different?

    ??? success "Solution"

        ```txt
        bronze/images/batch-000: 2370 new
        bronze/images/batch-001: 150 new
        bronze/labels/batch-000: 1 new
        ```

        The second run reports 0 new everywhere. We measured 45 seconds for the first run, which only had to
        download the 150 images of `batch-001`, and 12 seconds for the second. From an empty folder the download took
        about 5 minutes.

5. Now silver. Add these helpers to `layers.py`. `read_files` gives you the content of many files, and `decode` turns
    the content of one file into an image.

    ```python linenums="1" title="layers.py"
    --8<-- "s4_data_foundations/exercise_files/layers.py:read"
    ```

    Then write `load_batch(data_root, batch)`, which returns a table for one batch:

    * If the batch has no `labels.csv`, print `batch-001 pending: 150 images, no labels` and return `None`.
    * Otherwise return one row per image with its `path` relative to the data root, the `sha256` of its bytes, its
        `batch`, `label`, `width` and `height`. The `image` column in `labels.csv` holds the same paths.
    * Do not hide problems. An image that can't be decoded, an image without a label and a label without an image must
        all stay in the table, with missing values.

    ??? success "Solution"

        ```python linenums="1" title="layers.py"
        --8<-- "s4_data_foundations/exercise_files/layers.py:silver"
        ```

6. Every image also needs a split. The obvious way is to shuffle the images with a fixed seed and cut the list in three
    parts of 80%, 10% and 10%. The seed makes this reproducible, but what happens when a batch is added?

    Try it. List the images in `data/bronze/images/`, sorted by batch and name, and split them with
    `np.random.default_rng(42).permutation(n)`: once for the 2,370 images of `batch-000`, and once for all 2,520. How
    many images of `batch-000` end up in another split? How many of them were in the test set and are now in the
    training set?

    ??? success "Solution"

        ```python linenums="1" title="split_experiment.py"
        from pathlib import Path

        import numpy as np


        def shuffle_split(n: int) -> np.ndarray:
            """Split n images 80/10/10 with a seeded shuffle."""
            order = np.random.default_rng(42).permutation(n)
            split = np.full(n, "train")
            split[order[int(0.8 * n) : int(0.9 * n)]] = "val"
            split[order[int(0.9 * n) :]] = "test"
            return split


        images = sorted(Path("data/bronze/images").glob("*/*.png"))
        n_old = sum(image.parent.name == "batch-000" for image in images)
        before = shuffle_split(n_old)
        after = shuffle_split(len(images))[:n_old]
        print("changed split:", (before != after).sum())
        print("test -> train:", ((before == "test") & (after == "train")).sum())
        print("train -> test:", ((before == "train") & (after == "test")).sum())
        ```

        ```txt
        changed split: 208
        test -> train: 6
        train -> test: 11
        ```

        The test set of the new dataset contains 11 images that an older model was trained on, so comparing the old
        and the new model on it is unfair. Every new batch moves more images around.

7. A split should therefore depend on the image and on nothing else. Write `assign_split(sha256)`: read the hash as a
    number, `int(sha256, 16) % 100`, and give 0-79 to `train`, 80-89 to `val` and 90-99 to `test`. Repeat the experiment
    with it. What do you give up compared to the shuffle?

    ??? success "Solution"

        ```python linenums="1" title="layers.py"
        --8<-- "s4_data_foundations/exercise_files/layers.py:split"
        ```

        No image changes split, however many batches arrive:

        <figure markdown>
        ![Test images that change split](../figures/split_stability_light.svg#only-light){ width="900" }
        ![Test images that change split](../figures/split_stability_dark.svg#only-dark){ width="900" }
        <figcaption> Each mark is one image from the test set of batch-000, before batch-001 is added. </figcaption>
        </figure>

        You give up exact sizes: we get 1,894/245/231 images and not 1,896/237/237. For small datasets or rare classes,
        check that every class is present in every split. Hashing also only recognizes identical *files*: ten nearly
        identical frames of one video are ten different hashes. In that case, hash what they share, such as the
        name of the video.

8. Write `build_silver(batches)`. It gets the list of tables from `load_batch`, where pending batches are `None`, and
    returns one table with exactly the columns in `SILVER_COLUMNS`, sorted by batch and path. Use the pandas type
    `Int64` for the sizes, since it is an integer type that allows missing values. To save the table, add

    ```python linenums="1" title="layers.py"
    --8<-- "s4_data_foundations/exercise_files/layers.py:save_silver"
    ```

    ??? success "Solution"

        ```python linenums="1" title="layers.py"
        --8<-- "s4_data_foundations/exercise_files/layers.py:build_silver"
        ```

9. The last layer is gold. Write `build_gold(silver, data_root)`, which returns a dictionary with the keys `train`,
    `val` and `test`, and `save_gold(gold, data_root)`, which writes each of them with `torch.save` to
    `gold/<split>.pt`:

    * Each split is `{"images": ..., "labels": ...}`: a `uint8` tensor of shape `[N, 3, 64, 64]` and an `int64` tensor
        with the index of each label in `CLASSES`, both in the row order of silver.
    * Resize with `ImageOps.fit`, as `data.py` does. It crops the center square first, so a phone photo is not squashed.

    Then add a `build` command that runs all steps.

    ??? success "Solution"

        ```python linenums="1" title="layers.py"
        --8<-- "s4_data_foundations/exercise_files/layers.py:gold"
        ```

        ```python linenums="1" title="layers.py"
        @app.command()
        def build(data_root: str = "data") -> None:
            """Rebuild silver and gold from bronze."""
            silver = build_silver([load_batch(data_root, batch) for batch in list_bronze(data_root)])
            save_silver(silver, data_root)
            gold = build_gold(silver, data_root)
            save_gold(gold, data_root)
            rows = {split: len(gold[split]["labels"]) for split in SPLITS}
            print(f"silver: {len(silver)} rows, gold: {rows}")
        ```

10. Is your pipeline deterministic? Build the layers and print the hashes of the files with this script:

    ```python linenums="1" title="hash_layers.py"
    import hashlib
    from pathlib import Path

    for path in sorted([*Path("data/silver").iterdir(), *Path("data/gold").iterdir()]):
        print(hashlib.sha256(path.read_bytes()).hexdigest()[:16], path)
    ```

    ```bash
    uv run src/<project_name>/layers.py build
    uv run hash_layers.py
    ```

    Then delete `data/silver` and `data/gold` (never `data/bronze`), build again and compare. If a hash changed, find
    out why. Finally, add a column with `datetime.now()` in `save_silver`, see what happens to the
    hashes, and remove it again.

    ??? success "Solution"

        ```txt
        batch-001 pending: 150 images, no labels
        silver: 2370 rows, gold: {'train': 1894, 'val': 245, 'test': 231}
        ```

        The build takes about 15 seconds and gives the same four hashes every time. Yours can differ from your
        neighbor's: another version of pandas, pyarrow or Pillow may write other bytes for the same content. That is
        why `uv.lock` belongs in git, too.

        The usual reasons for a hash that changes between two runs are timestamps, files that are listed in no fixed
        order, looping over a `set`, and random numbers without a seed. With the `datetime.now()` column, silver changes
        in every run while gold stays the same, because gold does not use the column.

## Versioning and lineage

The layers can now be rebuilt from bronze and a commit. What is missing is a record that connects them: *this* model was
trained on *this* gold, which was built from *this* silver by *this* commit. That chain is called **lineage**.

In [Logging](../s3_reproducibility/logging.md) you logged a model as a W&B artifact. Datasets can be artifacts as well,
and a run can also declare which artifacts it *uses*. W&B connects the two into a graph. This is the lineage of the
model you will have at the end of this module:

```mermaid
flowchart LR
    A1[(rps-bronze:v0)] -->|build-silver| A2[(rps-silver:v0)]
    A2 -->|build-gold| A3[(rps-gold:v0)]
    A3 -->|train| A4[rps-classifier:v0]
```

The boxes are artifacts. The arrows are runs, and each run knows the git commit it ran from.

Bronze is logged as a [reference artifact](https://docs.wandb.ai/models/artifacts/track-external-files): W&B stores the
path and checksum of every file, but not the files. Bronze only grows, and we do not want to upload all of it again and
again. Silver and gold are small, so W&B stores a copy.

### ❔ Exercises

1. Add these two helpers, which work for a folder and for a bucket:

    ```python linenums="1" title="layers.py"
    --8<-- "s4_data_foundations/exercise_files/layers.py:helpers"
    ```

    Then write `log_artifacts(data_root)`. It starts three runs, one after the other:

    | `job_type` | Uses | Logs (type `dataset`) |
    | --- | --- | --- |
    | `log-bronze` | | `rps-bronze`, a reference to `bronze/` |
    | `build-silver` | `rps-bronze` | `rps-silver`, with `images.parquet` |
    | `build-gold` | `rps-silver` | `rps-gold`, with `train.pt`, `val.pt` and `test.pt` |

    * `run.log_artifact(artifact).wait()` waits for the upload and returns the logged version. Pass that object to
        `run.use_artifact` in the next run. Why not `"rps-bronze:latest"`?
    * Give `rps-gold` the metadata `rows` (the number of images per split) and `classes`.
    * Write the version and digest of gold to the summary of the last run, as `gold_version` and `gold_digest`, and
        print them.
    * If the environment variable `WANDB_MODE` is `disabled`, print one line and log nothing.

    Call it at the end of `build`. Do not run it yet: exercise 2 explains why.

    ??? success "Solution"

        If somebody in your group logs a new version between your two runs, `latest` points to their data, and your
        lineage is wrong.

        ```python linenums="1" title="layers.py"
        --8<-- "s4_data_foundations/exercise_files/layers.py:lineage"
        ```

    !!! warning "The references only work on your machine"

        `rps-bronze` contains addresses such as `file:///home/you/project/data/bronze/...`. Your teammates can see the
        checksums but can't download the files. This is solved when bronze moves to a bucket.

2. Commit your code first, and then run the build. Why in that order?

    ```bash
    git add .gitignore pyproject.toml uv.lock src/
    git commit -m "Add the data layers"
    uv run src/<project_name>/layers.py build
    ```

    If your API key is in a `.env` file, write `uv run --env-file .env ...` here and in the exercises below.

    ??? success "Solution"

        W&B stores the commit hash of the run. If you have changes that are not committed, that hash points to other
        code than the code that built the data.

3. Run the same build once more. Which versions do you have now?

    ??? success "Solution"

        ```txt
        rps-gold:v0 4d2c3dc1c1ad5de92aa3f9857a089162
        ```

        Both builds print the same line. W&B compares the content, and the same content does not become a new version.
        This only works because the pipeline is deterministic.

4. Next, train on the gold *artifact* and not on the files in `data/gold`. Write `train_gold.py`, based on your
    `train.py`:

    * Start the run with `job_type="train"`, and get the data with `run.use_artifact("rps-gold:latest").download()`,
        which returns the folder the files were downloaded to.
    * Use `val.pt` after every epoch and `test.pt` once, at the end.
    * Log the model as an artifact named `rps-classifier` of type `model`, with the file `model.pth` and the test
        accuracy as metadata.

    Commit the script, and train:

    ```bash
    uv run src/<project_name>/train_gold.py
    ```

    ??? success "Solution"

        We got a test accuracy of 0.92 and 0.94 in two runs of 10 epochs, each about a minute on a CPU.

        ```python linenums="1" title="train_gold.py"
        --8<-- "s4_data_foundations/exercise_files/train_gold.py"
        ```

5. Open your project in the W&B web app (it now lives on CoreWeave Forge). Click **Artifacts** in the
    sidebar, select `rps-classifier` and open its **Lineage** tab. Follow the graph back to bronze, and find the commit
    that built your gold data.

6. The same graph is available from Python, which is how a program can find the training data of a model. Write a short
    script that starts at `rps-classifier:latest` and walks back to `rps-bronze`. You need `wandb.Api().artifact(...)`,
    `artifact.logged_by()` and `run.used_artifacts()`.

    ??? success "Solution"

        ```python linenums="1" title="lineage.py"
        import wandb

        artifact = wandb.Api().artifact("<entity>/<project>/rps-classifier:latest")
        while artifact:
            run = artifact.logged_by()
            print(f"{artifact.name} was logged by {run.job_type} at commit {run.commit[:7]}")
            artifact = next(iter(run.used_artifacts()), None)
        ```

        ```txt
        rps-classifier:latest was logged by train at commit 06c9ca8
        rps-gold:v0 was logged by build-gold at commit 98a8ea7
        rps-silver:v0 was logged by build-silver at commit 98a8ea7
        rps-bronze:v0 was logged by log-bronze at commit 98a8ea7
        ```

        The model and its data come from different commits, and both are on record.

## 🧠 Knowledge check

1. You find an image in `batch-000` with a wrong label. Why should you not correct it in `labels.csv`, and what do you
    do instead?

    ??? success "Solution"

        If bronze changes, older versions of silver and gold can no longer be rebuilt from it, and nobody can see what
        was changed or why. Correct it in the code that builds silver. The correction is then in git, with an author and
        a commit message.

2. A teammate deletes `data/gold`. Another one deletes `data/bronze`. How bad is each?

    ??? success "Solution"

        Gold is no problem: run `build`, or download the artifact. Bronze is a real loss. `rps-bronze` still lists every
        file with its checksum, but not the content. Our copy can be downloaded again, but for data you collected
        yourself bronze is what you need a backup of.

3. Why is `split` a column in silver, and not something the training script decides?

    ??? success "Solution"

        Every model that uses the dataset gets the same split, so their test accuracies can be compared. The split is
        also versioned together with the data.

That is the module on data layers. You have a pipeline that turns bronze into training data in a reproducible way, and a
model that knows where its data came from. `batch-001` is still pending.
