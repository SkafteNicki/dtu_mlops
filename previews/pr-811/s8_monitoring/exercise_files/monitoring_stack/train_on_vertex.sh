#!/usr/bin/env bash
# Train and evaluate a candidate as a Vertex AI custom job, and wait until it has finished.
#
#   ./train_on_vertex.sh gs://$PROJECT-data/evaluations/<id>.json
#
# The job runs the trainer image (trainer.dockerfile, entrypoint train_loop.py) on one CPU machine, as the service
# account loop-jobs, and writes the evaluation to the given URI. The script exits 0 only if the job succeeded.
# Environment: PROJECT, REGION, REPO, DATA_ROOT, BUCKET, WANDB_PROJECT, and WANDB_ENTITY if you set it for W&B.
set -euo pipefail

: "${PROJECT:?}" "${REGION:?}" "${REPO:?}" "${DATA_ROOT:?}" "${BUCKET:?}" "${WANDB_PROJECT:?}"
EVALUATION=${1:?usage: ./train_on_vertex.sh gs://<data bucket>/evaluations/<id>.json}
if [[ ! $EVALUATION =~ ^"$DATA_ROOT"/evaluations/[A-Za-z0-9._-]+\.json$ ]]; then
    echo "the evaluation must be $DATA_ROOT/evaluations/<id>.json, not $EVALUATION" >&2
    exit 2
fi
for VALUE in "$PROJECT" "$REGION" "$REPO" "$DATA_ROOT" "$BUCKET" "$WANDB_PROJECT" "${WANDB_ENTITY:-x}"; do
    if [[ ! $VALUE =~ ^[A-Za-z0-9._/:-]+$ ]]; then  # each one is written into the job's config below
        echo "unexpected characters in $VALUE" >&2
        exit 2
    fi
done

# Environment variables for the container can only be given in a config file. The W&B key is not one of them: the
# job fetches it from Secret Manager itself, with its service account (train_loop.py, WANDB_SECRET).
CONFIG=$(mktemp)
trap 'rm -f "$CONFIG"' EXIT
cat > "$CONFIG" <<EOF
workerPoolSpecs:
  - machineSpec:
      machineType: e2-standard-4
    replicaCount: 1
    containerSpec:
      imageUri: $REPO/trainer:v1
      args: [--holdout, $DATA_ROOT/holdout, --evaluation, $EVALUATION, --storage, gs://$BUCKET]
      env:
        - {name: WANDB_PROJECT, value: $WANDB_PROJECT}
        - {name: WANDB_SECRET, value: projects/$PROJECT/secrets/wandb-api-key/versions/latest}
EOF
if [[ -n ${WANDB_ENTITY:-} ]]; then
    echo "        - {name: WANDB_ENTITY, value: $WANDB_ENTITY}" >> "$CONFIG"
fi

JOB=$(gcloud ai custom-jobs create --project="$PROJECT" --region="$REGION" --display-name=train-candidate \
    --config="$CONFIG" --service-account="loop-jobs@$PROJECT.iam.gserviceaccount.com" --format='value(name)')
if [[ -z $JOB ]]; then
    echo "Vertex AI did not return a job" >&2
    exit 1
fi
echo "started $JOB"
echo "logs: gcloud ai custom-jobs stream-logs $JOB --region=$REGION"

DEADLINE=$((SECONDS + 75 * 60))  # finding a machine and training take well under that; the workflow allows 90 minutes
while ((SECONDS < DEADLINE)); do
    STATE=$(gcloud ai custom-jobs describe "$JOB" --region="$REGION" --format='value(state)')
    case $STATE in
        JOB_STATE_SUCCEEDED) echo "$STATE"; exit 0 ;;
        JOB_STATE_FAILED | JOB_STATE_CANCELLED | JOB_STATE_EXPIRED) echo "$STATE" >&2; exit 1 ;;
        *) sleep 30 ;;
    esac
done
echo "the job did not finish in 75 minutes: cancelling it" >&2
gcloud ai custom-jobs cancel "$JOB" --region="$REGION"
exit 1
