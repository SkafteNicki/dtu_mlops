"""Export the labels of a batch from Label Studio, check them, and write them once as the batch's label snapshot.

    uv run python export_labels_solution.py --batch batch-002 --data-root $DATA_ROOT [--dispatch]

The snapshot is ``<data root>/bronze/labels/<batch>/labels.csv`` with the columns image, label, annotator and
labeled_at, one row per image, sorted by image. It is written create-only, so it is never edited: a second export of
the same batch is refused. A wrong label is fixed by a reviewed rule in the pipeline, not by changing bronze.

The export is treated like any input from outside: every task must point to an image of this batch in this bucket,
carry exactly one annotation that was not cancelled, choose one known class, and every landed image must be labelled.
Otherwise nothing is written. With ``--dispatch``, the snapshot then starts the automated loop (dispatch.py).

Environment: LABEL_STUDIO_URL (default http://localhost:8080), LABEL_STUDIO_API_KEY (your personal access token).
"""

import argparse
import csv
import io
import re
import sys
from datetime import UTC, datetime

from dataset import CLASSES
from label_batch import BATCH_NAME, label_studio
from window import Storage

COLUMNS = ("image", "label", "annotator", "labeled_at")


def image_uri_pattern(data_root: str, batch: str) -> re.Pattern:
    """The only image URIs a task of ``batch`` may have: a landed image of the batch, ``<id>.png``, in this bucket."""
    return re.compile(re.escape(f"{data_root.rstrip('/')}/bronze/images/{batch}/") + r"([0-9a-f]{32})\.png")


def field(obj: object, key: str) -> object:
    """``obj[key]`` if ``obj`` is a dict, else None: the export may hold anything where a dict should be."""
    return obj.get(key) if isinstance(obj, dict) else None


def task_label(task: object, pattern: re.Pattern) -> tuple[str, str, dict]:
    """The image id, the label and the annotation of one exported task. Raises ``ValueError`` if anything is off."""
    image = field(field(task, "data"), "image")
    match = pattern.fullmatch(image) if isinstance(image, str) else None
    if match is None:
        msg = f"{image!r} is not an image of this batch"
        raise ValueError(msg)
    annotations = field(task, "annotations")
    annotations = [a for a in annotations if not field(a, "was_cancelled")] if isinstance(annotations, list) else []
    if len(annotations) != 1 or not isinstance(annotations[0], dict):
        msg = f"{len(annotations)} annotations that were not cancelled, not exactly one"
        raise ValueError(msg)
    results = field(annotations[0], "result")
    choices = [field(field(r, "value"), "choices") for r in results] if isinstance(results, list) else []
    if len(choices) != 1 or not isinstance(choices[0], list) or len(choices[0]) != 1 or choices[0][0] not in CLASSES:
        msg = f"the choices {choices!r} are not exactly one of {CLASSES}"
        raise ValueError(msg)
    return match.group(1), choices[0][0], annotations[0]


def snapshot_rows(tasks: object, data_root: str, batch: str, landed: set[str]) -> list[dict]:
    """Check the exported ``tasks`` and turn them into the rows of the label snapshot, sorted by image.

    ``landed`` holds the ids of the images in ``bronze/images/<batch>/``. Raises ``ValueError`` listing every problem.
    """
    pattern, rows, problems = image_uri_pattern(data_root, batch), {}, []
    for task in tasks if isinstance(tasks, list) else [tasks]:
        try:
            image_id, label, annotation = task_label(task, pattern)
            if image_id in rows:
                msg = f"{image_id} is labelled in two tasks"
                raise ValueError(msg)
            rows[image_id] = {
                "image": f"bronze/images/{batch}/{image_id}.png",  # relative to the data root, as in every labels.csv
                "label": label,
                "annotator": annotator(field(annotation, "completed_by")),
                "labeled_at": labeled_at(field(annotation, "updated_at") or field(annotation, "created_at")),
            }
        except ValueError as err:
            problems.append(f"task {field(task, 'id')!r}: {err}")
    if missing := landed - rows.keys():
        problems.append(f"{len(missing)} landed images have no label, e.g. {sorted(missing)[0]}")
    if extra := rows.keys() - landed:
        problems.append(f"{len(extra)} labelled images were never landed, e.g. {sorted(extra)[0]}")
    if problems:
        raise ValueError("the export is not a complete set of labels:\n  " + "\n  ".join(problems))
    return [rows[image_id] for image_id in sorted(rows)]


def annotator(user_id: object) -> str:
    """Who labelled the image: the Label Studio user id, not a name or an email address."""
    if isinstance(user_id, bool) or not isinstance(user_id, int):
        msg = f"the annotator {user_id!r} is not a user id"
        raise ValueError(msg)  # noqa: TRY004  (the export's content is wrong, not a type in our code)
    return f"label-studio:{user_id}"


def labeled_at(value: object) -> str:
    """When the annotation was made or last changed, in UTC: ``2026-12-22T09:30:12Z``."""
    try:
        t = datetime.fromisoformat(str(value))
    except ValueError:
        t = None
    if t is None or t.tzinfo is None:
        msg = f"the time {value!r} is not an ISO 8601 time with a time zone"
        raise ValueError(msg)
    return t.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def to_csv(rows: list[dict]) -> bytes:
    """The rows as the label snapshot file."""
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=COLUMNS, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return buf.getvalue().encode()


def write_snapshot(storage: Storage, batch: str, rows: list[dict]) -> str:
    """Write the label snapshot of ``batch``, create-only. Returns its name relative to the data root."""
    name = f"bronze/labels/{batch}/labels.csv"
    if storage.names(f"bronze/labels/{batch}/"):
        sys.exit(f"{name} exists: a label snapshot is written once and never changed")
    storage.write(name, to_csv(rows))  # create-only: fails, rather than replace a snapshot written in the meantime
    return name


def export_tasks(batch: str) -> list:
    """All tasks of the batch's Label Studio project, with their annotations, as Label Studio's JSON export."""
    ls = label_studio()
    projects = [p for p in ls.projects.list() if p.title == batch]
    if len(projects) != 1:
        sys.exit(f"expected one Label Studio project named {batch}, found {len(projects)}")
    return ls.projects.exports.as_json(projects[0].id)


def main() -> None:
    """Export, check, snapshot and, with --dispatch, start the loop."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--batch", required=True, help="the batch, as given to label_batch.py")
    parser.add_argument("--data-root", required=True, help="where bronze/ is: gs://<bucket>")
    parser.add_argument("--dispatch", action="store_true", help="then start the automated loop (dispatch.py)")
    args = parser.parse_args()
    if not BATCH_NAME.fullmatch(args.batch):
        parser.error(f"not a batch name: {args.batch!r}")

    storage = Storage(args.data_root)
    landed = {n.rsplit("/", 1)[-1].removesuffix(".png") for n in storage.names(f"bronze/images/{args.batch}/")}
    if not landed:
        sys.exit(f"bronze/images/{args.batch}/ is empty: land the batch with label_batch.py first")
    try:
        rows = snapshot_rows(export_tasks(args.batch), args.data_root, args.batch, landed)
    except ValueError as err:
        sys.exit(str(err))
    name = write_snapshot(storage, args.batch, rows)
    counts = {label: sum(r["label"] == label for r in rows) for label in CLASSES}
    print(f"wrote {storage.uri}/{name}: {len(rows)} labels, {counts}")
    if args.dispatch:
        from dispatch import DispatchError, fire_dispatch

        try:
            fire_dispatch(args.batch)
        except (DispatchError, ValueError) as err:  # the snapshot is written either way: only the event is missing
            sys.exit(
                f"the snapshot is written, but the event was not sent: {err}\n"
                f"send it again with: uv run python dispatch.py {args.batch}"
            )
        print(f"sent the new-labels event for {args.batch}")


if __name__ == "__main__":
    main()
