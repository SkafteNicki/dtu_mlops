# DTU MLOps course

Course material for the Machine Learning Operations course at DTU. These terms are used across the course modules,
starting with S4 Data foundations, and should be used with exactly these meanings.

## Data foundations

**Bronze**:
The data as it arrived, in batches under `bronze/`. It is append-only: a file that has landed is never edited or
deleted.
_Avoid_: raw data, landing zone

**Silver**:
One table with one row per labeled image, `silver/images.parquet`, rebuilt from all of bronze by every pipeline run.
_Avoid_: interim data, cleaned data

**Gold**:
The model input built from silver: one file of image and label tensors per split, `gold/{train,val,test}.pt`.
_Avoid_: processed data, features, training set (that is only its train split)

**Data root**:
The folder or bucket that holds `bronze/`, `silver/` and `gold/`; every path in the pipeline is relative to it.
_Avoid_: data directory, base path

**Flow**:
One of the two entrypoints of the pipeline: `land` downloads new batches into bronze, `build` rebuilds silver and gold
from bronze and is the one that runs in a container.
_Avoid_: job, DAG, workflow

**Reference labels**:
The labels of `batch-001` that come with the dataset, under `reference/`; a second annotator to compare with, not the
truth, and the catch-up path for whoever can't label.
_Avoid_: ground truth, gold labels

**Silver rule**:
A git-tracked row in `silver_rules.csv` that drops or relabels one image on the way from bronze to silver, and says
why.
_Avoid_: label fix, override, patch

**Lineage**:
The recorded chain from a model back to the bronze it was built from: which run used and logged which artifact, at which
git commit.
_Avoid_: provenance, history

## Monitoring

**Monitoring layers**:
The four levels a deployed model is watched at: **system** (is the machine and process healthy), **service** (are
requests answered, how fast and how often they fail), **data** (does the input still look like what the model was
trained on) and **model** (are the predictions still good).
_Avoid_: monitoring levels, metric types

**Production window**:
The requests the deployed service answered in a time span, kept as one stored image and one JSON record per request
under `production/` in GCS.
_Avoid_: production data, request log, live data, inference log

**Reference data**:
The data the live model was trained on, found through the model's lineage; drift is measured against it.
_Avoid_: baseline, training distribution, reference dataset

**Drift job**:
The scheduled batch job that compares a production window with the reference data of the model version that answered
it, and pushes the result to a Prometheus Pushgateway.
_Avoid_: drift detector, drift service, drift API

**Holdout set**:
A fixed set of real photos used only to compare a candidate model with the live model; it never enters `bronze/`.
_Avoid_: test set, validation set, evaluation set

## Closing the loop

**Pending batch**:
A batch of images in `bronze/` that has no label snapshot yet; the pipeline skips it until it is labelled.
_Avoid_: unlabelled batch, raw batch, new data

**Label snapshot**:
The `bronze/labels/<batch>/labels.csv` file written once from a labelling export, after the whole batch has been
labelled and checked; it is never edited, and wrong labels are fixed by reviewed rules in the pipeline.
_Avoid_: label export, annotations file, label sync

**Promotion gate**:
The pure function that compares the holdout metrics of the candidate model and the live model and returns `promote` or
`keep`; missing, invalid or incomparable metrics keep the live model.
_Avoid_: quality gate, model check, champion-challenger test

**Promotion**:
Deploying the candidate model as the new live model and moving the W&B `production` alias to it, in that order.
_Avoid_: release, rollout, model push

## Deployment

**Live model**:
The model version that serves production traffic right now, the one the W&B `production` alias points to.
_Avoid_: production model, current model, champion

**Candidate model**:
A newly trained model version that is not yet serving production traffic and has to prove itself against the live
model, first on the holdout set and then, optionally, in a deployment test.
_Avoid_: new model, challenger, retrained model

**Shadow deployment**:
Running the candidate model on a copy of production traffic while users only ever receive the live model's answers.
_Avoid_: dark launch, traffic mirroring, shadow test

**Canary deployment**:
Sending a small, growing share of production traffic to the candidate model, with an automatic rollback when a
guardrail on errors or latency fails.
_Avoid_: canary release, gradual rollout, progressive rollout

**A/B test**:
Splitting users, not requests, at random between the live model and the candidate model for a fixed sample size, and
deciding with a statistical test which one is better.
_Avoid_: split test, online experiment, bucket test
