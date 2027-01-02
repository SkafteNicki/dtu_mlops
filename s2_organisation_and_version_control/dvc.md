![Logo](../figures/icons/dvc.png){ align=right width="130"}

# Data Version Control

---

!!! info "Core Module"

In this module, we are going to return to version control. However, this time we are going to focus on version control
of data. The reason we need to separate between standard version control and data version control comes down to one
problem: size.

Classic version control was developed to keep track of code files, which are all simple text files. Even a codebase that
contains 1000+ files with millions of lines of code can probably be stored in less than a single gigabyte (GB). On the
other hand, the size of data can be drastically bigger. As most machine learning algorithms only get better with the
more data that you feed them, we are seeing models today that are being trained on petabytes of data (1.000.000 GB).

Because this is an important concept there exist a couple of frameworks that have specialized in versioning data such as
[DVC](https://dvc.org/), [DAGsHub](https://dagshub.com/), [Deep Lake](https://www.activeloop.ai/),
[Modelstore](https://modelstore.readthedocs.io/en/latest/) and [ModelDB](https://github.com/VertaAI/modeldb/).
Regardless of the framework, they all implement more or less the same concept: instead of storing the actual data files
or in general storing any large *artifact* files, we instead store a pointer to these large files. We then version
control the pointer instead of the artifact.

<figure markdown>
![Image](figures/dvc_git_artifact.png){ width="700" }
<figcaption>
<a href="https://madewithml.com/courses/mlops/versioning/"> Image credit </a>
</figcaption>
</figure>

We are in this course going to use `DVC`, originally developed by [iterative.ai](https://iterative.ai/) and now
maintained by [lakeFS](https://lakefs.io/). The same ecosystem also provides tools for automating machine learning,
which we are going to focus on later.

## DVC: What is it?

DVC (Data Version Control) is simply an extension of `git` to not only version data but also models and experiments in
general. But how does it deal with these large data files? Essentially, `DVC` will just keep track of a
small *metafile* that will then point to some remote location where your original data is stored. Metafiles
essentially work as placeholders for your data files. Your large data files are then stored in some remote location such
as a bucket in the cloud, a server or simply another folder.

<figure markdown>
![Image](figures/dvc_overview.png){ width="700" }
<figcaption>
<a href="https://www.analyticsvidhya.com/blog/2021/06/mlops-versioning-datasets-with-git-dvc/"> Image credit </a>
</figcaption>
</figure>

As the figure shows, we now have two remote locations: one for code and one for data. We use `git pull/push` for the
code and `dvc pull/push` for the data. The key concept is the connection between the data file `model.pkl` which is
fairly large and its respective *metafile* `model.pkl.dvc` which is very small. The large file is stored in the data
remote and the metafile is stored in the code remote.

## ❔ Exercises

If in doubt about some exercises, we recommend checking out the [documentation for DVC](https://dvc.org/doc) as
it contains excellent tutorials.

The exercises are done in your Rock-Paper-Scissors repository from the module on
[code structure](code_structure.md). You should have the data in `data/raw` and the processed tensors in
`data/processed`.

1. Install DVC:

    ```bash
    uv add "dvc>=3.68"
    ```

    Older versions can crash with `cannot import name '_DIR_MARK'`, so check that `uv run dvc --version` prints at least
    `3.68.0`.

2. In your Rock-Paper-Scissors repository run the following command from the terminal:

    ```bash
    uv run dvc init
    ```

    This will set up `dvc` for this repository (similar to how `git init` will initialize a git repository).
    These files should be committed using standard `git` to your repository, together with your new dependency.
    Otherwise, nobody who clones your repository has `dvc` installed:

    ```bash
    git add .dvc .dvcignore pyproject.toml uv.lock
    git commit -m "Set up DVC"
    ```

3. Next, DVC needs a **remote**: the place where it stores the data. A remote can be a bucket in the cloud, but also a
    folder on your own computer, and that is what we start with. The folder has to be *outside* your repository. We put
    it right next to it:

    ```bash
    uv run dvc remote add -d storage ../dvc_storage
    ```

    The `-d` flag makes it the default remote, and `storage` is the name we give it. DVC creates the folder the first
    time you push to it.

    A folder on your own laptop is enough to learn how DVC works, but nobody else can reach it, and it is no backup if
    the laptop breaks. In the module on [using the cloud](../s6_the_cloud/using_the_cloud.md) you move the data to a
    bucket, which solves both.

    ??? note "Optional: use Google Drive or a server as the remote instead"

        === "Google Drive"

            !!! warning

                Since August 2024, Google blocks the app that DVC uses by default to access Google Drive. It only works
                if you create your own Google Cloud project first. This takes a while, and you don't need it for the
                rest of the course.

            Start by reading this
            [GitHub issue](https://github.com/treeverse/dvc/issues/10516#issuecomment-2289652067) and follow the
            [instructions for setting up a custom Google Cloud project](https://dvc.org/doc/user-guide/data-management/remote-storage/google-drive#using-a-custom-google-cloud-project-recommended).
            Then install the Google Drive extension:

            ```bash
            uv add dvc-gdrive
            ```

            Go to your Google Drive and create a new folder called `dtu_mlops_data`. Then copy the unique identifier
            belonging to that folder as shown in the figure below, and use it to add the remote:

            <figure markdown>
            ![Image](figures/dvc_google_drive.png){ width="1000" }
            </figure>

            ```bash
            uv run dvc remote add -d storage gdrive://<your_identifier>
            ```

            The first `dvc push` asks you to authenticate in your browser. If that fails later on, delete the folder
            `$CACHE_HOME/pydrive2fs/{gdrive_client_id}` and try again. `$CACHE_HOME` is `~/Library/Caches` on macOS,
            usually `~/.cache` on Linux and `{user}/AppData/Local` on Windows.

        === "A server over SSH"

            If you have access to a server, for example
            [DTU HPC via SSH](https://www.hpc.dtu.dk/?page_id=2501), you can add a
            [remote over SSH](https://doc.dvc.org/user-guide/data-management/remote-storage/ssh). Install the
            extension with `uv add dvc-ssh`.

4. Check the content of the file `.dvc/config`. Does it contain a pointer to your remote storage? The path is written
    relative to the `.dvc` folder, so it has one `../` more than the one you typed. Afterwards, make sure to add this
    file to the next commit we are going to make:

    ```bash
    git add .dvc/config
    ```

5. The first version of our data is `batch-000`: 2,370 training images, together with the 372 test images. Before you
    add it, check three things:

    * *Is the processed data up to date?* This should print 2370:

        ```bash
        uv run python -c "import torch; print(len(torch.load('data/processed/train_images.pt')))"
        ```

    * *Is the data tracked by git?* Run `git ls-files data`. If it lists any files, you have committed your data to git
        at some point, and `dvc add` will refuse to take it over. Stop tracking it (the files stay on your disk):

        ```bash
        git rm -r --cached data
        git commit -m "Stop tracking data in git"
        ```

    * *Are there files that are not data?* The `hf download` command keeps its own bookkeeping in a hidden `.cache`
        folder next to the images, with two small files per image. Tell DVC to ignore it by adding this line to the file
        `.dvcignore`, which works just like `.gitignore`:

        ```txt
        .cache/
        ```

6. Call the `dvc add` command on your data files exactly like you would add a file with `git` (you do not need to
    add every file by itself as you can directly add the `data/` folder):

    ```bash
    uv run dvc add data/
    ```

    Doing this should create a human-readable file with the extension `.dvc`. This is the *metafile* as explained
    earlier that will serve as a placeholder for your data. If you are on Windows and this step fails you may need to
    install `pywin32`. At the same time, the `data` folder should have been added to the `.gitignore` file that marks
    which files should not be tracked by git. Confirm that this is correct.

7. Now we are going to add, commit and tag the *metafiles*, so we can restore to this stage later on. Commit and tag
    the files, which should look something like this:

    ```bash
    git add data.dvc .gitignore .dvcignore
    git commit -m "First version of the data, containing 2,370 training images"
    git tag -a "v1.0" -m "data v1.0"
    ```

8. Finally, push your data to the remote storage using `dvc push`, and your code, with the tag, to GitHub:

    ```bash
    uv run dvc push
    git push --follow-tags
    ```

    Look inside the `dvc_storage` folder. You will see that the data is not in a recognizable format anymore due to the
    way that `dvc` packs and tracks the data. The boring detail is that `dvc` converts the data into
    [content-addressable storage](https://en.wikipedia.org/wiki/Content-addressable_storage), where every file is named
    after a hash of its content. A file that is part of ten versions of your data is therefore only stored once.
    Finally, make sure that your data is not stored in your GitHub repository.

9. After completing the above steps, it is very easy to get set up with both code and data by simply running

    ```bash
    git clone <my_repository>
    cd <my_repository>
    uv run dvc pull
    ```

    Try doing this to make sure that the commands indeed download both your code and data. Clone into the folder that
    holds both your repository and `dvc_storage`, under another name (`git clone <my_repository> <another_name>`). Why
    does `dvc pull` fail if you clone somewhere else?

    ??? success "Solution"

        The remote is the relative path `../dvc_storage`, so DVC looks for a `dvc_storage` folder next to the *clone*.
        Somewhere else there is no such folder, and `dvc pull` reports missing cache files. A remote in the cloud has
        the same address from everywhere and doesn't have this problem.

10. Let's now look at the process of creating a new version of our data. The dataset comes with 150 more training
    images, `batch-001`, which we have left out until now. The labels of this batch are kept apart from the others, in a
    folder called `reference`. Download both into your `data/raw` folder (less than a minute):

    ```bash
    uvx --from huggingface_hub hf download skaftenicki/rock-paper-scissors --repo-type dataset --revision v1 \
        --local-dir data/raw --include "images/batch-001/*" --include "reference/batch-001/*"
    ```

    Then move the labels to where the labels of `batch-000` are:

    ```bash
    mv data/raw/reference/batch-001 data/raw/labels/
    rm -r data/raw/reference
    ```

    Rerun your data pipeline to incorporate the new data into the files in your `processed` folder. How many training
    images do you have now?

    ??? success "Solution"

        ```bash
        uv run invoke preprocess-data
        uv run python -c "import torch; print(len(torch.load('data/processed/train_images.pt')))"
        ```

        There should be 2,520 training images: 2,370 from `batch-000` and 150 from `batch-001`. If you still have 2,370,
        your `data.py` only reads `batch-000`. Change it to read every batch that has a `labels.csv`, as the solution in
        [code structure](code_structure.md) does.

11. Redo the above steps, adding the new data using `dvc`, committing and tagging the metafiles as `v2.0`, e.g. the
    following commands should be executed (with appropriate input):

    `dvc add -> git add -> git commit -> git tag -> dvc push -> git push`.

    How many files does `dvc push` upload this time, and why not all of them?

    ??? success "Solution"

        ```bash
        uv run dvc add data/
        git add data.dvc
        git commit -m "Second version of the data, containing 2,520 training images"
        git tag -a "v2.0" -m "data v2.0"
        uv run dvc push
        git push --follow-tags
        ```

        Around 154 files: the 150 new images, their label file, the two processed files with the training data, and a
        list of all files in the new version. The files that did not change are already in the remote.

12. Let's say that you wanted to go back to the state of your data in v1.0. If the above steps have been done correctly,
    you should be able to do this using:

    ```bash
    git checkout v1.0
    uv run dvc checkout
    ```

    Confirm that you have reverted to the original data: the training data has 2,370 images again, and `batch-001` is
    gone from `data/raw`. Then return to the newest version, which we use in the rest of the course:

    ```bash
    git switch main
    uv run dvc checkout
    ```

13. (Optional) Finally, it is important to note that `dvc` is not only intended to be used to store data files but also
    any other large files such as trained model weights (with billions of parameters these can be quite large). For
    example, if we always store our best-performing model in a file called `best_model.ckpt` then we can use `dvc` to
    version control it, store it online and make it easy for others to download. Feel free to experiment with this using
    your model checkpoints.

In general `dvc` is a great framework for version-controlling data and models. However, it is important to note that it
does have some performance issues when dealing with datasets that consist of many files. Therefore, if you are ever
working with a dataset that consists of many small files, it can be a
[good idea to](https://fizzylogic.nl/2023/01/13/did-you-know-dvc-doesn-t-handle-large-datasets-neither-did-we-and-here-s-how-we-fixed-it):

* Zip files into a single archive and then version control the archive. The `zip` archive should be placed in a
    `data/raw` folder and then unzipped in the `data/processed` folder.

* If possible turn your data into 1D arrays, then it can be stored in a single file such as `.parquet` or `.csv`.
    This is especially useful for tabular data. Then you can version control the single file instead of the many files.

## 🧠 Knowledge check

1. How do you know that a repository is using dvc?

    ??? success "Solution"

        Similar to a git repository having a `.git` directory, a repository using dvc needs to have a `.dvc` folder.
        Alternatively you can use the `dvc status` command.

2. Assume you just added a folder called `data/` that you want to track with `dvc`. What is the sequence of 5 commands
    to successfully version control the folder? (assuming you already set up a remote)

    ??? success "Solution"

        ```bash
        uv run dvc add data/
        git add .
        git commit -m "added raw data"
        git push
        uv run dvc push
        ```

That's all for this module. With the combined power of `git` and `dvc` we should be able to version control everything in
our development pipeline such that no changes are lost (assuming we commit regularly). It should be noted that `dvc`
offers more than just data version control, so if you want to deep dive into `dvc` we recommend their
[pipeline](https://dvc.org/doc/user-guide/pipelines/defining-pipelines) feature and how this can be used to set up
version-controlled [experiments](https://dvc.org/doc/command-reference/exp).

You will meet `dvc` again several times in the course:

* In [Using the cloud](../s6_the_cloud/using_the_cloud.md) you move your data from the local folder to a bucket.
* In [GitHub Actions](../s5_continuous_integration/github_actions.md) and
    [Continuous machine learning](../s5_continuous_integration/cml.md) a workflow pulls your data and reacts when it
    changes. Both need the bucket, so you return to those exercises after Using the cloud.
* In [Closing the loop](../s8_monitoring/closing_the_loop.md) a changed `.dvc` file starts the retraining of a deployed
    model.
