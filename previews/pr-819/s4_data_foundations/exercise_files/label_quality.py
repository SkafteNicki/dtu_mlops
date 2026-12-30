"""Rank all images by how little a model that never saw them believes their label."""

import fsspec
import pandas as pd
import torch
import typer
from layers import CLASSES, SPLITS, uri
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline


def main(data_root: str = "data", top: int = 20) -> None:
    """Print the images with the lowest out-of-fold probability for their own label."""
    silver = pd.read_parquet(uri(data_root, "silver/images.parquet"))
    images, tables = [], []
    for split in SPLITS:  # gold has the row order of silver, so we can find the path of every tensor
        with fsspec.open(uri(data_root, f"gold/{split}.pt"), "rb") as f:
            images.append(torch.load(f)["images"])
        tables.append(silver[silver["split"] == split])
    table = pd.concat(tables, ignore_index=True)
    small = torch.nn.functional.avg_pool2d(torch.cat(images).float() / 255, 4)  # 16x16 is enough here, and fast

    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
    model = make_pipeline(PCA(50, random_state=0), LogisticRegression(max_iter=1000))
    proba = cross_val_predict(model, small.flatten(1).numpy(), table["label"], cv=folds, method="predict_proba")
    # the columns of proba are the sorted classes, which is the order of CLASSES
    table["self_confidence"] = proba[range(len(table)), [CLASSES.index(label) for label in table["label"]]]
    table["predicted"] = [CLASSES[i] for i in proba.argmax(axis=1)]
    lowest = table.nsmallest(top, "self_confidence")[["path", "label", "predicted", "self_confidence"]]
    print(lowest.to_string(index=False, float_format="%.3f"))


if __name__ == "__main__":
    typer.run(main)
