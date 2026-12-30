"""``layers.py`` with a ``build`` that applies the silver rules and validates every layer before it is saved.

Only ``build`` is new. In your own project you change it in ``layers.py`` and do not need this file.
"""

import typer
from layers import (
    SPLITS,
    build_gold,
    build_silver,
    land,
    list_bronze,
    load_batch,
    log_artifacts,
    save_gold,
    save_silver,
)
from pandera.errors import SchemaErrors
from rules import apply_rules, read_rules
from schemas import report, validate_gold, validate_silver

app = typer.Typer()
app.command()(land)


# --8<-- [start:build]
@app.command()
def build(data_root: str = "data") -> None:
    """Rebuild silver and gold from bronze, validate them and log the lineage."""
    try:
        rules = read_rules()
        silver = build_silver([load_batch(data_root, batch) for batch in list_bronze(data_root)])
        silver = validate_silver(apply_rules(silver, rules))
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
    # --8<-- [end:build]


if __name__ == "__main__":
    app()
