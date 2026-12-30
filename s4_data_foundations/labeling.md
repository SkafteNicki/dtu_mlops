![Logo](../figures/icons/labelstudio.png){ align=right width="130"}

# Labeling

---

!!! info "Core Module"

`batch-001` has been in bronze since the last module, and every build skips it, because nobody has said what is in its
150 images. Today that somebody is you. Labeling 150 images by hand takes about ten minutes. The harder part is what
happens to the labels afterwards: can you still say, a year from now, which labels a model was trained on, who made
them, and when?

## Labels are data

We label in [Label Studio](https://labelstud.io/), an open source tool that shows one image after the other in the
browser and stores the answers in its own database. In that database a label can be changed or deleted at any time. That
is what you want while you are labeling, and what you don't want for data that a model has been trained on.

So we treat Label Studio as the *working copy*. When the whole batch is labeled, a script checks the labels and writes
them to bronze as one file, `labels.csv`. This file is the **label snapshot**. It is the record: it is written once, and
from then on the pipeline reads it like any other file in bronze and does not need to know that Label Studio exists.

<figure markdown>
![From Label Studio to the label snapshot in bronze](../figures/labeling_snapshot_light.svg#only-light){ width="1000" }
![From Label Studio to the label snapshot in bronze](../figures/labeling_snapshot_dark.svg#only-dark){ width="1000" }
<figcaption> Image by Laurence Moroney (CC BY 2.0). </figcaption>
</figure>

The label snapshot of `batch-000` already shows the format:

| Column | Content |
| --- | --- |
| `image` | The path of the image, relative to the data root |
| `label` | `paper`, `rock` or `scissors` |
| `annotator` | Who labeled it: `original` for the labels of `batch-000`, `label-studio:<user id>` for yours |
| `labeled_at` | When, in UTC |

We store a user id, because the labels will later be copied to a bucket and to W&B, where e-mail addresses don't belong.
Every Label Studio numbers its own users, so the first account is user 1 on each of your machines. In a team, let one
person label a whole batch, and note in your project who it was.

### ❔ Exercises

??? tip "You can't run Label Studio?"

    The dataset comes with **reference labels** for `batch-001`, which you can use as the label snapshot. Run this
    script in the root of your project, read the exercises on `snapshot_labels.py` anyway, and continue at the exercise
    that rebuilds the layers. The `annotator` column says `reference`, so everybody can see where the labels came from.

    ```python linenums="1" title="use_reference_labels.py"
    from pathlib import Path

    from huggingface_hub import hf_hub_download

    reference = hf_hub_download(
        "skaftenicki/rock-paper-scissors", "reference/batch-001/labels.csv", repo_type="dataset", revision="v1"
    )
    target = Path("data/bronze/labels/batch-001/labels.csv")
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("xb") as f:  # x: never replace an existing snapshot
        f.write(Path(reference).read_bytes())
    ```

1. Start Label Studio from the root of your project. It may show the files below `data/`, and nothing else on your
    machine. The first start takes about a minute.

    === "Using uv (Linux/Mac)"

        ```bash
        uv tool install --python 3.12 label-studio==1.23.2 --with "sentry-sdk<3"
        export LABEL_STUDIO_LOCAL_FILES_SERVING_ENABLED=true
        export LABEL_STUDIO_LOCAL_FILES_DOCUMENT_ROOT="$PWD/data"
        label-studio start --internal-host localhost
        ```

    === "Using uv (Windows)"

        ```bat
        uv tool install --python 3.12 label-studio==1.23.2 --with "sentry-sdk<3"
        set LABEL_STUDIO_LOCAL_FILES_SERVING_ENABLED=true
        set LABEL_STUDIO_LOCAL_FILES_DOCUMENT_ROOT=%cd%\data
        label-studio start --internal-host localhost
        ```

    === "Using Docker"

        ```bash
        docker run -d --name label-studio -p 127.0.0.1:8080:8080 \
            -v label-studio-data:/label-studio/data -v "$(pwd)/data:/rps:ro" \
            -e LABEL_STUDIO_LOCAL_FILES_SERVING_ENABLED=true \
            -e LABEL_STUDIO_LOCAL_FILES_DOCUMENT_ROOT=/rps \
            heartexlabs/label-studio:1.23.2
        ```

        The image is about 1.5 GB. Inside the container your `data/` folder is called `/rps`, and it is read-only. On
        Linux the container runs as another user than you: if only you can read the files in `data/`, add
        `--user root`.

    `uv tool install` gives Label Studio its own environment, away from your project. The extra `sentry-sdk<3` is needed
    because Label Studio 1.23.2 does not start with version 3 of that package.

    Open <http://localhost:8080> and click *Sign up*. Any e-mail address and password will do, since the account only
    exists on your machine. Why do we tell Label Studio to listen on `localhost` only?

    ??? success "Solution"

        By default it listens on all network interfaces. Everybody on the same Wi-Fi could then sign up in your Label
        Studio and look at the files in `data/`.

2. Click *Create Project* and call it `batch-001`: one project per batch, with the same name, is how our script will
    find it. Under *Labeling Setup*, choose *Custom template*, replace the code with this, and click *Save*.

    ```xml linenums="1" title="rps_label_config.xml"
    --8<-- "s4_data_foundations/exercise_files/rps_label_config.xml"
    ```

    What would happen if you wrote `Rock` instead of `rock`?

    ??? success "Solution"

        Silver would have a fourth class with about 50 images, and `build_gold` would crash on it, because `Rock` is not
        in `CLASSES`. We can catch this earlier, when we take the snapshot.

3. Connect the images. In the project, go to *Settings* → *Cloud Storage* → *Add Source Storage*, choose *Local Files*,
    and click *Next*:

    * *Storage Title*: `bronze batch-001`
    * *Absolute local path*: the full path of `data/bronze/images/batch-001` on your machine, or
        `/rps/bronze/images/batch-001` if you use Docker. Click *Test Connection*, then *Next*.
    * *Import Method*: *Files*. *File Name Filter*: `.*\.png`. Click *Load Preview*, then *Next* and *Save & Sync*.

    <figure markdown>
    ![Import settings of the source storage](../figures/label_studio_storage.png){ width="650" }
    <figcaption> The third step, here for Label Studio in Docker. </figcaption>
    </figure>

    The project now has 150 tasks. Why do we not simply drag the images into the *Import* window?

    ??? success "Solution"

        An import uploads a *copy* of every image, under a new name, into Label Studio's own storage. With a source
        storage a task only holds the address of the image, such as
        `/data/local-files/?d=bronze/images/batch-001/img-000.png`. That is how we get from a label back to the image in
        bronze.

4. Label the batch. Click *Label All Tasks*, press ++1++, ++2++ or ++3++ for the class, and ++ctrl+enter++ to submit.

    <figure markdown>
    ![Labeling an image in Label Studio](../figures/label_studio_labeling.png){ width="800" }
    </figure>

    Click *Skip* on one of the images, so that you can see what happens to it. Stop when Label Studio says *No More
    Tasks Left in Queue*.

## From Label Studio to bronze

Label Studio can also write labels to a folder by itself, with *Add Target Storage*. We don't use that for bronze: it
writes a file for every annotation, and writes it again when the annotation changes. Bronze would then follow every
edit, and could contain half a batch. We write our own script, which has two rules:

* **All or nothing.** Every image of the batch has exactly one valid label. Otherwise nothing is written.
* **Once.** An existing snapshot is never replaced.

### ❔ Exercises

1. Label Studio has a Python SDK. We put it in its own dependency group, because only this script needs it: the pipeline
    that we later run in a container should not install it.

    ```bash
    uv add --group labeling label-studio-sdk
    ```

    Then get a token: click your initials at the top right, *Account & Settings* → *Personal Access Token* → *Create New
    Token*. Add it to the `.env` file in your project, and check that git ignores that file:

    ```txt title=".env"
    LABEL_STUDIO_API_KEY=<your token>
    ```

    ```bash
    git check-ignore .env
    ```

2. Create `src/<project_name>/snapshot_labels.py` with the code below. It gets the tasks from Label Studio and the list
    of images from bronze.

    ??? example "The start of `snapshot_labels.py`"

        ```python linenums="1" title="snapshot_labels.py"
        --8<-- "s4_data_foundations/exercise_files/snapshot_labels.py:head"
        ```

    `export_tasks` returns a list with one dictionary per task. This is one of them, without the fields we don't need:

    ```python
    {
        "data": {"image": "/data/local-files/?d=bronze/images/batch-001/img-000.png"},
        "annotations": [
            {
                "completed_by": 1,
                "was_cancelled": False,  # True if you clicked Skip
                "updated_at": "2026-12-30T14:37:53.401466Z",
                "result": [{"value": {"choices": ["paper"]}, "type": "choices"}],
            }
        ],
    }
    ```

    Write `task_row(task, landed)`, which turns one task into one row of the snapshot, a dictionary with the keys in
    `COLUMNS`. The time is in UTC, in the format `2026-12-30T14:37:53Z`. Raise a `ValueError` that names the image if

    * the image is not in `landed`, the images of this batch in bronze,
    * the task does not have exactly one annotation, where skipped ones do not count, or
    * the annotation is not exactly one of the `CLASSES`.

    ??? success "Solution"

        ```python linenums="1" title="snapshot_labels.py"
        --8<-- "s4_data_foundations/exercise_files/snapshot_labels.py:task_row"
        ```

3. Write the other two functions:

    * `snapshot_rows(tasks, landed)` returns a table with one row per image, sorted by image. If anything is wrong, it
        raises *one* `ValueError` with *all* problems, one per line. Which two problems can `task_row` not see, because
        it only looks at one task?
    * `write_snapshot(snapshot, data_root, batch)` writes `bronze/labels/<batch>/labels.csv` through fsspec, and fails
        if the file exists. Look up what the mode `"xb"` does. Why is it better than checking `fs.exists` first?

    ??? success "Solution"

        `task_row` can't see an image that has no task at all, and an image that is in two tasks.

        With `fs.exists`, two teammates who run the script at the same moment can both see that there is no file, and
        the second one overwrites the first. With `"xb"`, checking and creating are one operation, also in a bucket.

        ```python linenums="1" title="snapshot_labels.py"
        --8<-- "s4_data_foundations/exercise_files/snapshot_labels.py:snapshot"
        ```

    Finish the file with:

    ```python linenums="1" title="snapshot_labels.py"
    --8<-- "s4_data_foundations/exercise_files/snapshot_labels.py:main"
    ```

4. Run it, with the image that you skipped still in the batch:

    ```bash
    uv run --env-file .env --group labeling src/<project_name>/snapshot_labels.py --batch batch-001
    ```

    Then repair the batch. Click the task in the list of tasks, then *Cancel skip*, choose the class and submit. Write
    the snapshot, and try to write it once more.

    ??? success "Solution"

        We had skipped one image and labeled another one twice:

        ```txt
        nothing is written. Problems in batch-001: 2
        bronze/images/batch-001/img-019.png has 2 annotations, not 1
        bronze/images/batch-001/img-147.png has 0 annotations, not 1
        ```

        At that point Label Studio showed *Submitted annotations: 150* below the 150 tasks. The total looked right,
        and the batch was not. After the repair:

        ```txt
        bronze/labels/batch-001/labels.csv: 150 labels, {'rock': 52, 'scissors': 51, 'paper': 47}
        ```

        The second attempt is refused:

        ```txt
        bronze/labels/batch-001/labels.csv exists: a label snapshot is written once and never changed
        ```

5. Rebuild the layers. You don't have to change `layers.py`. Keep the old silver table (on Windows with `copy` and
    backslashes in the paths), commit, and build:

    ```bash
    cp data/silver/images.parquet data/old_silver.parquet
    git add pyproject.toml uv.lock src/
    git commit -m "Add the label snapshot script"
    uv run --env-file .env src/<project_name>/layers.py build
    ```

    Now check with a few lines of pandas that every image that was in the old table is in the new one, in the same
    split. Which versions do the artifacts have in W&B?

    ??? success "Solution"

        ```python linenums="1" title="compare_silver.py"
        import pandas as pd

        old = pd.read_parquet("data/old_silver.parquet")
        new = pd.read_parquet("data/silver/images.parquet")
        both = old.merge(new, on="path", suffixes=("_old", "_new"))
        print(len(old), len(new), len(both), (both["split_old"] == both["split_new"]).all())
        ```

        ```txt
        silver: 2520 rows, gold: {'train': 2010, 'val': 259, 'test': 251}
        rps-gold:v1 0ef7454a2d459b5f3002f04950d74a9b
        ```

        ```txt
        2370 2520 2370 True
        ```

        The line about the pending batch is gone, and bronze, silver and gold are all at `v1`. Your digest is another
        one than ours if one of your labels is.

6. Stop Label Studio with ++ctrl+c++, or remove the container and its database:

    ```bash
    docker rm -f label-studio
    docker volume rm label-studio-data
    ```

    You don't need the database any more, because the labels are in bronze. In
    [Closing the loop](../s8_monitoring/closing_the_loop.md) you will do the same again with photos from your deployed
    model. The images are in a bucket then, and a script made for that writes the same kind of label snapshot.

7. (Optional) How good are your labels? A common check is to let two people label the same images and count how often
    they agree. Your second person is the set of reference labels. **Cohen's kappa** corrects the agreement for chance:
    two people who guess among three classes agree on a third of the images, and get a kappa of 0. Download
    `reference/batch-001/labels.csv` with `hf_hub_download`, list the images where you disagree, and compute kappa with
    `sklearn.metrics.cohen_kappa_score`. Who is right about those images?

    ??? success "Solution"

        We made five mistakes on purpose. The script also prints the confusion matrix, which we left out here:

        ```txt
                                      image label_mine label_reference
        bronze/images/batch-001/img-040.png       rock           paper
        bronze/images/batch-001/img-077.png       rock           paper
        bronze/images/batch-001/img-103.png   scissors           paper
        bronze/images/batch-001/img-118.png       rock        scissors
        bronze/images/batch-001/img-136.png   scissors            rock

        agreement: 0.967, Cohen's kappa: 0.950
        ```

        The reference labels are just another annotator, who can be wrong too. Look at the images before you decide.

        ```python linenums="1" title="label_agreement.py"
        --8<-- "s4_data_foundations/exercise_files/label_agreement.py"
        ```

8. (Optional) Usually there are no reference labels, but a model can point at suspicious ones. Train a simple classifier
    on gold with cross-validation, so that every image gets a prediction from a model that has not seen it. Then rank
    all images by the probability the model gives to *their own label*, and look at the 20 lowest. Are they wrong
    labels, or difficult images?

    ??? success "Solution"

        All five of our mistakes are in the lowest 20, and one of them is ranked as the most suspicious of all. The
        other 15 are images where the *model* is wrong, such as the first frames of `paper03`. The list tells you where
        to look, and a human still has to decide.

        ```python linenums="1" title="label_quality.py"
        --8<-- "s4_data_foundations/exercise_files/label_quality.py"
        ```

        The package [cleanlab](https://github.com/cleanlab/cleanlab) does this more thoroughly, but its company was
        bought in January 2026 and there has been no release since: check such things before you depend on a package.

## 🧠 Knowledge check

1. You find a wrong label in `batch-001`, a week after you wrote the snapshot. A teammate suggests to correct it in
    Label Studio and write the snapshot again. What do you answer?

    ??? success "Solution"

        A model may have been trained on the old snapshot, and replacing it destroys the record of what that model has
        seen. Bronze stays as it is. The label is corrected by code on the way to silver, where the correction is in git
        with a reason.

2. What does the pipeline do with a batch that has no label snapshot, and with a batch whose snapshot misses one image?

    ??? success "Solution"

        The first is a pending batch. That is normal, and the build skips it. The second is an error. Our script never
        writes such a snapshot, but if one gets into bronze in another way, the image shows up in silver without a
        label.

3. Label Studio's database is deleted by accident. What have you lost?

    ??? success "Solution"

        For batches with a snapshot, nothing that the pipeline needs. For a batch that was being labeled, all of the
        work, since the snapshot is only written at the end.

That is the module on labeling. All 2,520 images are now in your dataset, and every label has an annotator and a time.
