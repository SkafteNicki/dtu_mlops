![Logo](../figures/icons/pandera.png){ align=right width="130"}

# Validation

---

!!! info "Optional Module"

Your pipeline builds whatever it finds. If a file in the next batch is cut off halfway, or somebody typed `Rock` where
it should say `rock`, you find out when `build_gold` crashes with an error that says little about the data. That is the
good case. An image that is in the dataset twice, or a batch where two labels are swapped, crashes nothing: the model is
trained, and it is a bit worse than it should be.

In this module the pipeline checks each layer before it saves it. When a check fails, the build stops and says which
image is the problem. You then fix the data with a rule that is in git, and bronze stays as it is.

## What can go wrong with data

There are two kinds of checks, and you need both:

| | Asks | Examples |
| --- | --- | --- |
| **Schema checks** | Does the table have the right form? | A column is missing, a number is stored as text, a value is missing |
| **Content checks** | Do the values make sense? | A label is not a class, an image is there twice, an image is in the wrong split |

Neither kind can see that an image of a rock is labeled `paper`. That is a valid label, and it takes a person or a model
to notice it, as in the last two exercises of [Labeling](labeling.md).

Both layers are checked right before they are saved. `load_batch` only writes down what it finds, with missing values
for what it can't find, and leaves the judgment to the checks.

<figure markdown>
![The pipeline with its two checks](../figures/validation_flow_light.svg#only-light){ width="1000" }
![The pipeline with its two checks](../figures/validation_flow_dark.svg#only-dark){ width="1000" }
<figcaption> The two checks of the pipeline, and the way back for a batch that fails. </figcaption>
</figure>

We check silver with [pandera](https://pandera.readthedocs.io/). You describe a table as a class, and pandera compares a
dataframe with it:

```python
import pandas as pd
import pandera.pandas as pa


class PersonSchema(pa.DataFrameModel):
    name: str = pa.Field(str_matches=r"^[A-Z]", unique=True)
    age: pd.Int64Dtype = pa.Field(ge=0)

    class Config:
        strict = True  # other columns are not allowed

    @pa.dataframe_check
    def bob_is_an_adult(cls, df: pd.DataFrame) -> pd.Series:  # one True or False per row
        return (df["name"] != "Bob") | (df["age"] >= 18)


PersonSchema.validate(df, lazy=True)
```

`validate` returns the dataframe if it is valid. Otherwise it raises an error, and with `lazy=True` that error lists
*all* problems and not only the first one. Missing values are not allowed unless you say so. A well-known alternative is
[Great Expectations](https://greatexpectations.io/), a larger framework that also builds reports for whole databases.

### ❔ Exercises

1. Add pandera to your project:

    ```bash
    uv add "pandera[pandas]"
    ```

    Then create `src/<project_name>/schemas.py` with a `SilverSchema`, and a function `validate_silver(silver)` that
    validates a table with it. A valid silver table has these seven columns and no others, without missing values:

    | Column | Must be |
    | --- | --- |
    | `path` | `bronze/images/<batch>/<file>`, and unique |
    | `sha256` | 64 characters from `0-9a-f`, and unique |
    | `batch` | A string |
    | `label` | One of the three classes |
    | `width`, `height` | `Int64`, at least 64 |
    | `split` | `train`, `val` or `test`, and the one that follows from `sha256` |

    For the last check, compute the split again inside `schemas.py`. Why do we not import `assign_split` for that?

    ??? success "Solution"

        If the check calls `assign_split`, it compares the function with itself, and a bug in the function passes.
        For the same reason, `schemas.py` has its own list of classes.

        ```python linenums="1" title="schemas.py"
        --8<-- "s4_data_foundations/exercise_files/schemas.py:silver"
        ```

2. Does your real data pass? Read `data/silver/images.parquet` in a small script and validate it. Then change a few
    values in the dataframe, validate it again, and look at `error.failure_cases` of the `SchemaErrors` you get.

    ??? success "Solution"

        ```python linenums="1" title="src/<project_name>/try_schema.py"
        import pandas as pd
        from pandera.errors import SchemaErrors
        from schemas import validate_silver

        silver = pd.read_parquet("data/silver/images.parquet")
        print("valid rows:", len(validate_silver(silver)))

        silver.loc[0, "label"] = "Rock"
        silver.loc[1, "width"] = 12
        try:
            validate_silver(silver)
        except SchemaErrors as error:
            print(error.failure_cases[["column", "check", "failure_case", "index"]])
        ```

        ```txt
        valid rows: 2520
          column                                check failure_case  index
        0  label  isin(['paper', 'rock', 'scissors'])         Rock      0
        1  width         greater_than_or_equal_to(64)           12      1
        ```

3. Gold is a dictionary of tensors and not a table, so pandera is of no use here. Write
    `validate_gold(gold, silver)` in plain Python. It raises a `ValueError` that names the split if

    * the images are not `uint8` with shape `[N, 3, 64, 64]`, or the labels are not `int64` with shape `[N]`, where `N`
        is the number of images that silver has in that split, or
    * the labels are anything else than 0, 1 and 2, each at least once.

    ??? success "Solution"

        ```python linenums="1" title="schemas.py"
        --8<-- "s4_data_foundations/exercise_files/schemas.py:gold"
        ```

4. Put both checks into `build`, each right before its layer is saved. If silver is not valid, `build` prints a report
    and exits with code 1. Add this function to `schemas.py`, which makes the report. What it adds to `failure_cases`
    is the path of each image:

    ??? example "The report"

        ```python linenums="1" title="schemas.py"
        --8<-- "s4_data_foundations/exercise_files/schemas.py:report"
        ```

    A failed gold check may just crash. Why is it fine to treat the two differently? Run the build on your real data to
    see that nothing has changed.

    ??? success "Solution"

        Bad silver means bad data. That will happen, and somebody has to find the image, so the message should help.
        If silver is valid and gold is not, there is most likely a bug in `build_gold`, and for a bug you want the
        traceback. Both end with an exit code that is not 0.

        ```python linenums="1" title="layers.py"
        from pandera.errors import SchemaErrors
        from schemas import report, validate_gold, validate_silver


        @app.command()
        def build(data_root: str = "data") -> None:
            """Rebuild silver and gold from bronze, validate them and log the lineage."""
            try:
                silver = build_silver([load_batch(data_root, batch) for batch in list_bronze(data_root)])
                silver = validate_silver(silver)
            except SchemaErrors as error:
                print(f"{report(error)}\nThe build stops here and saves nothing.")
                raise typer.Exit(1) from None
            save_silver(silver, data_root)
            gold = build_gold(silver, data_root)
            validate_gold(gold, silver)
            save_gold(gold, data_root)
            rows = {split: len(gold[split]["labels"]) for split in SPLITS}
            print(f"silver: {len(silver)} rows, gold: {rows}")
            log_artifacts(data_root)
        ```

        ```txt
        silver: 2520 rows, gold: {'train': 2010, 'val': 259, 'test': 251}
        rps-gold:v1 0ef7454a2d459b5f3002f04950d74a9b
        ```

        This is the version and the digest you had before: a check changes no data.

5. Now a batch with something wrong in it. You don't want to put that into your own bronze, where it would stay
    forever. Save this script in the root of your project. It copies your bronze to a **scratch data root** in the
    temporary folder of your machine, and adds a `batch-002` with 14 images there.

    ??? example "`make_broken_batch.py`"

        ```python linenums="1" title="make_broken_batch.py"
        --8<-- "s4_data_foundations/exercise_files/make_broken_batch.py"
        ```

    Then build from the scratch data root. We turn W&B off, because these versions should not end up in your project.

    === "Linux/Mac"

        ```bash
        uv run make_broken_batch.py --source data --target /tmp/rps-broken
        export WANDB_MODE=disabled
        uv run src/<project_name>/layers.py build --data-root /tmp/rps-broken
        echo $?  # the exit code
        ```

    === "Windows"

        ```bat
        uv run make_broken_batch.py --source data
        set WANDB_MODE=disabled
        uv run src/<project_name>/layers.py build --data-root %TEMP%\rps-broken
        echo %errorlevel%
        ```

    How many things are wrong with the batch, and with which images? What is in the scratch data root after the build?

    ??? success "Solution"

        ```txt
        SilverSchema found 6 problems:
                                              path column                value                               check
        bronze/images/batch-000/scissors01-060.png sha256 bccc4644d9fa6464892d                    field_uniqueness
               bronze/images/batch-002/img-006.png sha256 bccc4644d9fa6464892d                    field_uniqueness
               bronze/images/batch-002/img-011.png  label              missing                        not_nullable
               bronze/images/batch-002/img-008.png  label               lizard isin(['paper', 'rock', 'scissors'])
               bronze/images/batch-002/img-003.png  width              missing                        not_nullable
               bronze/images/batch-002/img-003.png height              missing                        not_nullable
        The build stops here and saves nothing.
        1
        ```

        There are four problems in six lines:

        * `img-003.png` can't be decoded, so its width and its height are missing.
        * `img-006.png` is the same file as an image in `batch-000`. Both are listed, because pandera can't know which
            of them you want to keep.
        * `img-008.png` has a label that is not a class.
        * `img-011.png` has no label.

        The scratch data root has no `silver` and no `gold` folder. In your own data root the last good version would
        still be there.

## Fixing bad data without touching bronze

You could now open `labels.csv` in the scratch bronze and correct it. The build would pass, and nobody would ever know
that the data was changed, or why. So bronze stays as it is, and the corrections go into a file of their own,
`silver_rules.csv`, next to `layers.py`. Each row is a **silver rule**, which says what to do with one image:

| Column | Content |
| --- | --- |
| `path` | The path of the image in bronze |
| `action` | `drop` leaves the image out, `relabel` gives it another label |
| `label` | The new label, empty for `drop` |
| `reason` | Why. Your colleagues will ask |

The file is in git and not in the data root. Rules are reviewed in a pull request like any other change to the pipeline,
and the commit that W&B stores with every run also tells which rules were used.

### ❔ Exercises

1. Create `src/<project_name>/silver_rules.csv` with only this line in it:

    ```txt title="silver_rules.csv"
    --8<-- "s4_data_foundations/exercise_files/silver_rules.csv"
    ```

    Then write two functions in `src/<project_name>/rules.py`:

    * `read_rules(path)` returns the rules as a table, and raises an error if the file is not valid. Which mistakes can
        you make in such a file? A `RuleSchema` can catch them.
    * `apply_rules(silver, rules)` returns silver without the dropped images and with the new labels. A relabeled image
        has exactly one row afterwards, also if it was labeled twice. A rule for an image that is not in silver does
        nothing.

    ??? success "Solution"

        An action that does not exist, a `relabel` without a valid label, a rule without a reason, and two rules for one
        image are all errors. A reason with a comma in it needs quotes, and without them the build stops.

        ```python linenums="1" title="rules.py"
        --8<-- "s4_data_foundations/exercise_files/rules.py:read"
        ```

        ```python linenums="1" title="rules.py"
        --8<-- "s4_data_foundations/exercise_files/rules.py:apply"
        ```

2. Import both in `layers.py` and call them in `build`. Should the rules be applied before or after the validation?

    Then write the rules that repair `batch-002`. Look at the images before you decide, and build from the scratch data
    root until it passes. How many rows does silver have?

    ??? success "Solution"

        Before. The rules are what makes the table valid, and a rule can be wrong too, so its result has to be checked.

        ```python linenums="1" title="layers.py"
        --8<-- "s4_data_foundations/exercise_files/layers_validated.py:build"
        ```

        ```txt title="silver_rules.csv"
        path,action,label,reason
        bronze/images/batch-002/img-003.png,drop,,the file is truncated
        bronze/images/batch-002/img-006.png,drop,,a copy of batch-000/scissors01-060.png
        bronze/images/batch-002/img-008.png,relabel,paper,lizard is not a class and the image shows paper
        bronze/images/batch-002/img-011.png,relabel,rock,the label was missing
        ```

        ```txt
        silver: 2532 rows, gold: {'train': 2020, 'val': 260, 'test': 252}
        WANDB_MODE is disabled: no lineage is logged
        ```

        Those are your 2,520 images and 12 of the 14 new ones. Nothing in the scratch bronze has changed.

3. The same file corrects real mistakes. If you compared your labels of `batch-001` with the reference labels or ranked
    them with a model in [Labeling](labeling.md), you have a list of images whose label may be wrong. If not, do one of
    those two exercises now. Look at the images, and add a `relabel` rule for each label that is wrong. Then turn W&B on
    again (`unset WANDB_MODE`, or `set WANDB_MODE=` on Windows), commit, and build from your own data root:

    ```bash
    git add pyproject.toml uv.lock src/ make_broken_batch.py
    git commit -m "Validate the layers and correct wrong labels in batch-001"
    uv run --env-file .env src/<project_name>/layers.py build
    ```

    Which of the three artifacts get a new version? What did the rules for `batch-002` do?

    ??? success "Solution"

        For the five mistakes we made on purpose:

        ```txt title="silver_rules.csv"
        bronze/images/batch-001/img-040.png,relabel,paper,labeled rock but the image shows paper
        bronze/images/batch-001/img-077.png,relabel,paper,labeled rock but the image shows paper
        bronze/images/batch-001/img-103.png,relabel,paper,labeled scissors but the image shows paper
        bronze/images/batch-001/img-118.png,relabel,scissors,labeled rock but the image shows scissors
        bronze/images/batch-001/img-136.png,relabel,rock,labeled scissors but the image shows rock
        ```

        ```txt
        silver: 2520 rows, gold: {'train': 2010, 'val': 259, 'test': 251}
        rps-gold:v2 71d91f7a85652188d956e1d663fd0bf6
        ```

        Silver and gold get a new version, and `rps-bronze` stays at `v1`: the data that arrived is the same, and the
        pipeline treats it differently. The rules for `batch-002` match no image in your data root and do nothing. If
        all your labels were right, nothing gets a new version.

4. (Optional) Not every surprise is an error. A batch with hardly any `scissors` may be a mistake, or somebody took
    their photos that way. Write a check that every class makes up at least 10% of every batch, and let it warn instead
    of fail, with `@pa.dataframe_check(raise_warning=True)`. Turn W&B off again, and try it on the scratch data root.
    Which of your other checks could be a warning?

    ??? success "Solution"

        ```python linenums="1" title="schemas.py"
            @pa.dataframe_check(raise_warning=True)
            def no_class_is_rare(cls, df: pd.DataFrame) -> bool:
                """Every class is at least 10% of every batch."""
                shares = pd.crosstab(df["batch"], df["label"], normalize="index").reindex(columns=CLASSES, fill_value=0)
                return bool((shares >= 0.1).all(axis=None))
        ```

        ```txt
        SchemaWarning: DataFrameSchema 'SilverSchema' failed series or dataframe validator 1: <Check no_class_is_rare>
        silver: 2532 rows, gold: {'train': 2020, 'val': 260, 'test': 252}
        WANDB_MODE is disabled: no lineage is logged
        ```

        Only one of the 12 images in `batch-002` shows scissors. A check should fail if the data is unusable or wrong
        for certain. That holds for all our other checks, except perhaps for the smallest size: an image of 60x60
        pixels still works, only worse. Warnings have a price, too. If nobody reads them, they are of no use.

## 🧠 Knowledge check

1. By accident, `labels.csv` has two rows for the same image, `rock` and `paper`. What does silver look like, and which
    checks fail?

    ??? success "Solution"

        The join gives two rows for that image, one for each label. `path` and `sha256` are then both not unique. A
        `relabel` rule fixes it: the image gets one row, with the label of the rule.

2. Why does the validation come before `save_silver` and `log_artifacts`, and not after them?

    ??? success "Solution"

        Whatever is saved or logged can be used. Training reads `rps-gold:latest`, so a bad version would be in the next
        model before anybody reads the error. Now a failed build leaves the last good version in place.

3. A teammate wants to add `silver = silver.dropna()` to `build_silver`, so that the pipeline does not fail so often.
    What do you say?

    ??? success "Solution"

        Then images disappear without anybody noticing. If a labeling script breaks and half of a batch has no labels,
        the build passes with half of the data. A `drop` rule also removes an image, but somebody looked at it first and
        wrote down why.

That is the module on validation. The pipeline now refuses bad data, tells you which image to look at, and keeps a
record of every correction. The checks and the rules move with it into the next module, [Pipelines](pipelines.md), and
you will need the rules again in [Closing the loop](../s8_monitoring/closing_the_loop.md), where the images come from
your deployed model.
