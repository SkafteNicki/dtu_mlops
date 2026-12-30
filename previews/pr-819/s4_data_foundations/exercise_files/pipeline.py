"""The data pipeline as two Prefect flows.

    uv run src/<project>/pipeline.py land     # download the dataset and add new batches to bronze
    uv run src/<project>/pipeline.py build    # rebuild silver and gold from everything in bronze

``build`` is what runs in a container, on a laptop or in the cloud. It only needs the data root and W&B, and a build
that fails ends with an exit code that is not 0.
"""

# --8<-- [start:tasks]
from functools import partial

import layers
import pandas as pd
import typer
from pandera.errors import SchemaErrors
from prefect import flow, task
from prefect.cache_policies import NO_CACHE
from rules import apply_rules, read_rules
from schemas import report, validate_gold, validate_silver

app = typer.Typer(pretty_exceptions_enable=False)

step = partial(task, cache_policy=NO_CACHE)  # by default Prefect hashes the inputs of a task, here whole datasets
download_batches = step(layers.download_batches, retries=3, retry_delay_seconds=[1, 2, 4])
land_batches = step(layers.land_batches)
load_batch = step(layers.load_batch)
build_silver = step(layers.build_silver)
save_silver = step(layers.save_silver)
build_gold = step(layers.build_gold)
check_gold = step(validate_gold, name="check_gold")
save_gold = step(layers.save_gold)
log_artifacts = step(layers.log_artifacts)
# --8<-- [end:tasks]


# --8<-- [start:check_silver]
@task(cache_policy=NO_CACHE)
def check_silver(silver: pd.DataFrame) -> pd.DataFrame:
    """Apply the silver rules and validate the result."""
    try:
        return validate_silver(apply_rules(silver, read_rules()))
    except SchemaErrors as error:
        raise ValueError(report(error)) from None  # pandera's own message does not say which image is wrong
    # --8<-- [end:check_silver]


# --8<-- [start:flows]
@app.command()
@flow(log_prints=True)
def land(download_dir: str = "data/rps", data_root: str = "data") -> None:
    """Download the dataset and add what is new to bronze."""
    download_batches(download_dir)
    land_batches(download_dir, data_root)


@app.command()
@flow(log_prints=True)
def build(data_root: str = "data") -> None:
    """Rebuild silver and gold from bronze, validate them and log the lineage."""
    silver = build_silver([load_batch(data_root, batch) for batch in layers.list_bronze(data_root)])
    silver = check_silver(silver)
    save_silver(silver, data_root)
    gold = build_gold(silver, data_root)
    check_gold(gold, silver)
    save_gold(gold, data_root)
    rows = {split: len(gold[split]["labels"]) for split in layers.SPLITS}
    print(f"silver: {len(silver)} rows, gold: {rows}")
    log_artifacts(data_root)


if __name__ == "__main__":
    app()
    # --8<-- [end:flows]
