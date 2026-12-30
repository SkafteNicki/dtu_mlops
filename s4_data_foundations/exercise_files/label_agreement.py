"""Compare your labels of batch-001 with the reference labels of the dataset."""

import pandas as pd
import typer
from huggingface_hub import hf_hub_download
from layers import CLASSES, REPO_ID, REVISION, uri
from sklearn.metrics import cohen_kappa_score, confusion_matrix


def main(data_root: str = "data") -> None:
    """Print the disagreements, the confusion matrix and Cohen's kappa."""
    # goes to the cache of the Hugging Face Hub: the reference labels must not end up in bronze
    reference = hf_hub_download(REPO_ID, "reference/batch-001/labels.csv", repo_type="dataset", revision=REVISION)
    labels = pd.read_csv(uri(data_root, "bronze/labels/batch-001/labels.csv")).merge(
        pd.read_csv(reference), on="image", suffixes=("_mine", "_reference"), validate="one_to_one"
    )
    mine, reference = labels["label_mine"], labels["label_reference"]
    print(labels.loc[mine != reference, ["image", "label_mine", "label_reference"]].to_string(index=False))
    print(pd.DataFrame(confusion_matrix(reference, mine, labels=CLASSES), index=CLASSES, columns=CLASSES))
    print(f"agreement: {(mine == reference).mean():.3f}, Cohen's kappa: {cohen_kappa_score(mine, reference):.3f}")


if __name__ == "__main__":
    typer.run(main)
