#!/usr/bin/env bash
# Runs the experiment configurations on the HERIDAL test photos, one after another.
#
#   bash run_experiments.sh                    all four: rekognition:1 rekognition:3 onnx:1 onnx:3
#   bash run_experiments.sh onnx:3             only some, as detector:tiles
#   MISSION=exp-ft-n-t3 bash run_experiments.sh onnx:3     a run with its own name (fine-tuned model)
#
# Each run switches the stack's configuration without rebuilding the image, copies the test photos
# into raw/<mission>/ inside S3 (all at once: this is also the burst test), waits until every photo
# has its record in DynamoDB and the queue is empty, then reports the dead-letter queue.
# Alerts stay off, so 101 photos don't send 101 emails. Needs no Docker.
set -euo pipefail
cd "$(dirname "$0")"
POLL=${POLL:-15}

if [ "$#" -eq 0 ]; then set -- rekognition:1 rekognition:3 onnx:1 onnx:3; fi

BUCKET="drone-sar-$(aws sts get-caller-identity --query Account --output text)"
QUEUE=$(aws sqs get-queue-url --queue-name drone-photos --query QueueUrl --output text)
DLQ=$(aws sqs get-queue-url --queue-name drone-photos-dlq --query QueueUrl --output text)
EXPECTED=$(aws s3 ls "s3://${BUCKET}/datasets/heridal-test/" | grep -c '\.jpg$' || true)
if [ "${EXPECTED}" -eq 0 ]; then
  echo "No photos in s3://${BUCKET}/datasets/heridal-test/ (step 5)" >&2
  exit 1
fi

# The queue -> Lambda trigger can come back disabled after a lab session ends: turn it back on.
TRIGGER=$(aws lambda list-event-source-mappings --function-name drone-processor \
  --query 'EventSourceMappings[0].UUID' --output text)
state=$(aws lambda get-event-source-mapping --uuid "${TRIGGER}" --query State --output text)
if [ "${state}" != "Enabled" ]; then
  reason=$(aws lambda get-event-source-mapping --uuid "${TRIGGER}" --query StateTransitionReason --output text)
  echo "The queue trigger was ${state} (${reason}); enabling it."
  aws lambda update-event-source-mapping --uuid "${TRIGGER}" --enabled >/dev/null
  until [ "$(aws lambda get-event-source-mapping --uuid "${TRIGGER}" --query State --output text)" = "Enabled" ]; do
    sleep 5
  done
fi

in_queue() {
  aws sqs get-queue-attributes --queue-url "${QUEUE}" \
    --attribute-names ApproximateNumberOfMessages ApproximateNumberOfMessagesNotVisible \
    --query 'Attributes.[ApproximateNumberOfMessages,ApproximateNumberOfMessagesNotVisible]' \
    --output text | awk '{print $1 + $2}'
}

wait_empty() {   # approximate counts lag: trust two zeros in a row
  zeros=0
  while [ "${zeros}" -lt 2 ]; do
    sleep "${POLL}"
    if [ "$(in_queue)" = "0" ]; then zeros=$((zeros + 1)); else zeros=0; fi
  done
}

records() {
  aws dynamodb query --table-name drone-detections --select COUNT --query Count --output text \
    --key-condition-expression "mission = :m" --expression-attribute-values "{\":m\":{\"S\":\"$1\"}}"
}

for run in "$@"; do
  detector=${run%%:*}
  tiles=${run##*:}
  short=${detector}
  if [ "${detector}" = "rekognition" ]; then short=rek; fi
  mission=${MISSION:-exp-${short}-t${tiles}}

  echo "== ${mission}: Detector=${detector} Tiles=${tiles}, ${EXPECTED} photos"
  if [ "$(in_queue)" != "0" ]; then
    echo "   waiting for the queue to empty first..."
    wait_empty
  fi
  SKIP_BUILD=1 bash deploy.sh "Detector=${detector}" "Tiles=${tiles}" MinConfidence=25 Alerts=off >/dev/null

  aws s3 cp "s3://${BUCKET}/datasets/heridal-test/" "s3://${BUCKET}/raw/${mission}/" --recursive --quiet
  start=$(date +%s)
  zeros=0
  while true; do
    sleep "${POLL}"
    done_count=$(records "${mission}")
    waiting=$(in_queue)
    elapsed=$(( $(date +%s) - start ))
    echo "   ${elapsed}s: ${done_count}/${EXPECTED} records, ${waiting} in the queue"
    if [ "${waiting}" = "0" ]; then zeros=$((zeros + 1)); else zeros=0; fi
    if [ "${done_count}" -ge "${EXPECTED}" ] && [ "${zeros}" -ge 2 ]; then break; fi
    if [ "${elapsed}" -gt 1200 ]; then
      echo "   Stopped waiting after 20 min: check the logs and the dead-letter queue." >&2
      break
    fi
  done
  failed=$(aws sqs get-queue-attributes --queue-url "${DLQ}" --attribute-names ApproximateNumberOfMessages \
    --query Attributes.ApproximateNumberOfMessages --output text)
  echo "   done: ${done_count}/${EXPECTED} records, ${failed} in the dead-letter queue"
done

echo
echo "Next: python evaluate.py --heridal ~/Downloads/heridal_keras_retinanet_voc <missions>"
