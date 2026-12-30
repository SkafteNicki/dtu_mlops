"""Write the labels of a finished Label Studio project to bronze, once, as the label snapshot of the batch.

    uv run --group labeling src/<project>/snapshot_labels.py --batch batch-001 [--data-root data]

The project in Label Studio has the name of the batch. Nothing is written unless every image of the batch has exactly
one label, and an existing snapshot is never replaced. This is the only code that knows Label Studio's format. It reads
projects whose images come from a Local Files storage; the Monitoring session has another script for a bucket.

Environment: LABEL_STUDIO_API_KEY, your personal access token, and LABEL_STUDIO_URL (default http://localhost:8080).
"""

# --8<-- [start:head]
import os
import sys
from collections import Counter
from datetime import UTC, datetime
from urllib.parse import parse_qs, urlsplit

import fsspec
import pandas as pd
import typer
from label_studio_sdk import LabelStudio
from layers import CLASSES, IMAGE_SUFFIXES

COLUMNS = ["image", "label", "annotator", "labeled_at"]


def export_tasks(batch: str) -> list[dict]:
    """All tasks of the Label Studio project named after the batch, with their annotations."""
    client = LabelStudio(
        base_url=os.environ.get("LABEL_STUDIO_URL", "http://localhost:8080"),
        api_key=os.environ["LABEL_STUDIO_API_KEY"],
    )
    projects = [project for project in client.projects.list() if project.title == batch]
    if len(projects) != 1:
        sys.exit(f"expected one Label Studio project named {batch}, found {len(projects)}")
    return client.projects.exports.as_json(projects[0].id)


def landed_images(data_root: str, batch: str) -> set[str]:
    """The paths of all images of a batch in bronze, relative to the data root."""
    fs, root = fsspec.url_to_fs(data_root)
    files = fs.find(f"{root}/bronze/images/{batch}")
    return {f.removeprefix(f"{root}/") for f in files if f.lower().endswith(IMAGE_SUFFIXES)}


def image_path(task: dict) -> str:
    """The image of a task, relative to the data root."""
    url = task["data"]["image"]  # /data/local-files/?d=bronze/images/batch-001/img-000.png
    return parse_qs(urlsplit(url).query).get("d", [url])[0].replace("\\", "/")  # Windows has backslashes here
    # --8<-- [end:head]


# --8<-- [start:task_row]
def task_row(task: dict, landed: set[str]) -> dict[str, str]:
    """The row of the label snapshot for one task. Raises ValueError if the task has no usable label."""
    path = image_path(task)
    if path not in landed:
        msg = f"{path} is not an image of this batch"
        raise ValueError(msg)
    annotations = [a for a in task["annotations"] if not a["was_cancelled"]]  # cancelled: somebody clicked Skip
    if len(annotations) != 1:
        msg = f"{path} has {len(annotations)} annotations, not 1"
        raise ValueError(msg)
    choices = [choice for result in annotations[0]["result"] for choice in result["value"].get("choices", [])]
    if len(choices) != 1 or choices[0] not in CLASSES:
        msg = f"{path} has the label {choices}, not one of {CLASSES}"
        raise ValueError(msg)
    labeled_at = datetime.fromisoformat(annotations[0]["updated_at"]).astimezone(UTC)
    return {
        "image": path,
        "label": choices[0],
        "annotator": f"label-studio:{annotations[0]['completed_by']}",
        "labeled_at": labeled_at.strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    # --8<-- [end:task_row]


# --8<-- [start:snapshot]
def snapshot_rows(tasks: list[dict], landed: set[str]) -> pd.DataFrame:
    """One row per image, sorted by image. Raises ValueError with every problem if the batch is not complete."""
    images = Counter(image_path(task) for task in tasks)
    problems = [f"{image} has no task" for image in sorted(landed - images.keys())]
    problems += [f"{image} is in {n} tasks" for image, n in images.items() if n > 1]
    rows = []
    for task in tasks:
        try:
            rows.append(task_row(task, landed))
        except ValueError as err:
            problems.append(str(err))
    if problems:
        raise ValueError("\n".join(problems))
    return pd.DataFrame(rows, columns=COLUMNS).sort_values("image", ignore_index=True)


def write_snapshot(snapshot: pd.DataFrame, data_root: str, batch: str) -> None:
    """Write bronze/labels/<batch>/labels.csv. Raises FileExistsError if there is one already."""
    fs, root = fsspec.url_to_fs(data_root)
    folder = f"{root}/bronze/labels/{batch}"
    content = snapshot.to_csv(index=False, lineterminator="\n").encode()
    fs.makedirs(folder, exist_ok=True)
    with fs.open(f"{folder}/labels.csv", "xb") as f:  # x: create the file, fail if it exists
        f.write(content)
    # --8<-- [end:snapshot]


# --8<-- [start:main]
def main(batch: str = "batch-001", data_root: str = "data") -> None:
    """Export the labels of a batch, check them, and write the label snapshot."""
    landed = landed_images(data_root, batch)
    if not landed:
        sys.exit(f"there are no images in bronze/images/{batch}")
    try:
        snapshot = snapshot_rows(export_tasks(batch), landed)
        write_snapshot(snapshot, data_root, batch)
    except FileExistsError:
        sys.exit(f"bronze/labels/{batch}/labels.csv exists: a label snapshot is written once and never changed")
    except ValueError as err:
        problems = str(err).splitlines()
        more = f"\n... and {len(problems) - 5} more" if len(problems) > 5 else ""
        sys.exit("\n".join([f"nothing is written. Problems in {batch}: {len(problems)}", *problems[:5]]) + more)
    print(f"bronze/labels/{batch}/labels.csv: {len(snapshot)} labels, {snapshot['label'].value_counts().to_dict()}")


if __name__ == "__main__":
    typer.run(main)
    # --8<-- [end:main]
