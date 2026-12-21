"""A second opinion on the drift job: Evidently's data drift report for the same window and the same reference data.

    uv run python evidently_report.py --storage storage --minutes 10      # writes evidently_report.html

It compares the same six image features and the predicted classes as drift.py, with Evidently's default tests and
thresholds instead of ours. Written for evidently 0.7.23, the version pinned in the course's pyproject.toml.
"""

import argparse
import os
from datetime import UTC, datetime, timedelta

import pandas as pd
from dataset import CLASSES
from drift import FEATURES, image_features
from evidently import DataDefinition, Dataset, Report
from evidently.presets import DataDriftPreset
from window import read_reference, read_window

# The predicted class is a category: "scissors" is not more than "paper". Evidently has to be told.
DEFINITION = DataDefinition(numerical_columns=list(FEATURES), categorical_columns=["predicted"])


def dataset(features: list, predicted: list[str]) -> Dataset:
    """One table: a row per image, a column per feature, plus the predicted class."""
    frame = pd.DataFrame(features, columns=list(FEATURES))
    frame["predicted"] = predicted
    return Dataset.from_pandas(frame, data_definition=DEFINITION)


def main() -> None:
    """Build the report for the last ``--minutes`` of the window, print its verdicts and save it as HTML."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--storage", default=os.environ.get("STORAGE_URI"), help="a folder or gs://<bucket>")
    parser.add_argument("--minutes", type=float, default=10, help="how far back the window goes")
    parser.add_argument("--out", default="evidently_report.html")
    args = parser.parse_args()

    until = datetime.now(UTC)
    records, images = read_window(args.storage, until - timedelta(minutes=args.minutes), until)
    if not records:
        msg = "no requests in the window"
        raise SystemExit(msg)
    version = records[-1]["model_version"]
    keep = [i for i, r in enumerate(records) if r["model_version"] == version]
    reference = read_reference(args.storage, version)

    snapshot = Report([DataDriftPreset()]).run(
        current_data=dataset(image_features(images[keep]), [records[i]["predicted"] for i in keep]),
        reference_data=dataset(reference.features, [CLASSES[k] for k in reference.predicted]),
    )
    for metric in snapshot.dict()["metrics"]:
        print(f"{metric['metric_name']}: {metric['value']}")
    snapshot.save_html(args.out)
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
