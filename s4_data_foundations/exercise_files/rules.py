"""Silver rules: reviewed corrections that are applied on the way from bronze to silver.

Each row of ``silver_rules.csv`` names one image by its path in bronze and says what to do with it:

    path,action,label,reason
    bronze/images/batch-001/img-000.png,relabel,rock,a fist and not paper
    bronze/images/batch-001/img-001.png,drop,,two hands in the picture

Bronze never changes, and git knows who added a rule and when.
"""

# --8<-- [start:read]
from pathlib import Path

import pandas as pd
import pandera.pandas as pa
from schemas import CLASSES

RULES_FILE = Path(__file__).with_name("silver_rules.csv")


class RuleSchema(pa.DataFrameModel):
    """At most one rule per image, and every rule has a reason."""

    path: str = pa.Field(str_startswith="bronze/images/", unique=True)
    action: str = pa.Field(isin=["drop", "relabel"])
    label: str = pa.Field(isin=[*CLASSES, ""])
    reason: str = pa.Field(str_matches=r"\s*\S")

    class Config:
        """A column that is not listed above is an error."""

        strict = True

    @pa.dataframe_check
    def relabel_has_a_label(cls, df: pd.DataFrame) -> pd.Series:  # noqa: N805
        """Without a new label there is nothing to relabel to."""
        return (df["action"] != "relabel") | (df["label"] != "")


def read_rules(path: Path = RULES_FILE) -> pd.DataFrame:
    """Read the rules, or raise ``SchemaErrors`` if the file is not valid."""
    rules = pd.read_csv(path, dtype=str, keep_default_na=False)  # an empty label stays "" and is not a missing value
    return RuleSchema.validate(rules, lazy=True)
    # --8<-- [end:read]


# --8<-- [start:apply]
def apply_rules(silver: pd.DataFrame, rules: pd.DataFrame) -> pd.DataFrame:
    """Return silver without the dropped images and with the new labels. A rule that matches no image does nothing."""
    dropped = rules.loc[rules["action"] == "drop", "path"]
    new_labels = rules[rules["action"] == "relabel"].set_index("path")["label"]

    silver = silver[~silver["path"].isin(dropped)]
    images = silver.loc[silver["sha256"].notna(), "path"]  # the other rows are labels without an image
    relabeled = silver["path"].isin(new_labels.index) & silver["path"].isin(images)
    # the rule replaces all labels of an image, so keep one row of it: one with the image and not only a label
    extra = silver["sha256"].isna() | silver.duplicated(["path", "sha256"])
    silver = silver[~(relabeled & extra)]
    label = silver["label"].mask(relabeled, silver["path"].map(new_labels))
    return silver.assign(label=label).reset_index(drop=True)
    # --8<-- [end:apply]
