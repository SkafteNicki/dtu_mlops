"""What silver and gold must look like. The pipeline checks each layer before it saves it.

This file does not read or write data, and it does not import the code it checks: the classes and the split are written
down here a second time, so that a mistake in the pipeline can't hide itself.
"""

# --8<-- [start:silver]
import pandas as pd
import pandera.pandas as pa
import torch
from pandera.errors import SchemaErrors

CLASSES = ["paper", "rock", "scissors"]
SPLITS = ["train", "val", "test"]


def expected_split(sha256: str) -> str:
    """The split that belongs to a hash: 80% train, 10% val, 10% test."""
    bucket = int(sha256, 16) % 100
    return "train" if bucket < 80 else "val" if bucket < 90 else "test"


class SilverSchema(pa.DataFrameModel):
    """One row per labeled image. No column may have missing values, which is pandera's default."""

    path: str = pa.Field(str_matches=r"^bronze/images/[^/]+/[^/]+$", unique=True)
    sha256: str = pa.Field(str_matches=r"^[0-9a-f]{64}$", unique=True)
    batch: str
    label: str = pa.Field(isin=CLASSES)
    width: pd.Int64Dtype = pa.Field(ge=64)
    height: pd.Int64Dtype = pa.Field(ge=64)
    split: str = pa.Field(isin=SPLITS)

    class Config:
        """A column that is not listed above is an error."""

        strict = True

    @pa.dataframe_check
    def split_follows_from_sha256(cls, df: pd.DataFrame) -> pd.Series:  # noqa: N805
        """An image is in the split its content decides."""
        expected = df["sha256"].map(expected_split, na_action="ignore")
        return expected.isna() | (df["split"] == expected)


def validate_silver(silver: pd.DataFrame) -> pd.DataFrame:
    """Return silver, or raise ``SchemaErrors`` with every problem in the table."""
    return SilverSchema.validate(silver, lazy=True)
    # --8<-- [end:silver]


# --8<-- [start:report]
def report(error: SchemaErrors, max_lines: int = 20) -> str:
    """The problems pandera found, as a table with the path of the image behind each of them."""
    cases = error.failure_cases
    # a check on the whole table reports every column of a row: keep only the last one
    repeated = cases.duplicated(["check", "index"], keep="last") & cases["index"].notna()
    cases = cases[~repeated | (cases["schema_context"] == "Column")]
    paths = error.data["path"].to_dict() if "path" in error.data else {}
    table = pd.DataFrame(
        {
            "path": [paths.get(index, "") for index in cases["index"]],
            "column": cases["column"],
            "value": [str(value)[:20] if pd.notna(value) else "missing" for value in cases["failure_case"]],
            "check": cases["check"],
        }
    )
    lines = [f"{error.schema.name} found {len(table)} problems:", table.head(max_lines).to_string(index=False)]
    if len(table) > max_lines:
        lines.append(f"... and {len(table) - max_lines} more")
    return "\n".join(lines)
    # --8<-- [end:report]


# --8<-- [start:gold]
def validate_gold(gold: dict[str, dict[str, torch.Tensor]], silver: pd.DataFrame) -> None:
    """Raise ``ValueError`` if a split of gold is not what a model expects or does not match silver."""
    for split in SPLITS:
        images, labels = gold[split]["images"], gold[split]["labels"]
        n = int((silver["split"] == split).sum())
        if images.dtype != torch.uint8 or images.shape != (n, 3, 64, 64):
            msg = f"{split}: images are {images.dtype} {tuple(images.shape)}, not torch.uint8 {(n, 3, 64, 64)}"
            raise ValueError(msg)
        if labels.dtype != torch.int64 or labels.shape != (n,):
            msg = f"{split}: labels are {labels.dtype} {tuple(labels.shape)}, not torch.int64 {(n,)}"
            raise ValueError(msg)
        if labels.unique().tolist() != list(range(len(CLASSES))):
            msg = f"{split}: labels are {labels.unique().tolist()}, not one of each of {CLASSES}"
            raise ValueError(msg)
    # --8<-- [end:gold]
