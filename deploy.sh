#!/usr/bin/env bash
# Builds the Lambda image, pushes it to ECR and creates/updates the CloudFormation stack.
#
#   First time:        EMAIL=you@example.com bash deploy.sh
#   Code changes:      bash deploy.sh
#   Change the mode:   SKIP_BUILD=1 bash deploy.sh Detector=onnx Tiles=3 Alerts=off
#
# Any NAME=value argument is passed to CloudFormation as a parameter override.
# Parameters you don't pass keep their current value.
set -euo pipefail

REGION=us-east-1
STACK=drone-sar
REPO=drone-sar
ACCOUNT=$(aws sts get-caller-identity --query Account --output text)
REGISTRY="${ACCOUNT}.dkr.ecr.${REGION}.amazonaws.com"
if [ "$(uname -m)" = "arm64" ]; then PLATFORM=linux/arm64; ARCH=arm64; else PLATFORM=linux/amd64; ARCH=x86_64; fi

PARAMS=("Architecture=${ARCH}")

if ! aws cloudformation describe-stacks --region "${REGION}" --stack-name "${STACK}" >/dev/null 2>&1; then
  if [ -z "${EMAIL:-}" ]; then
    echo "First deployment: run it as  EMAIL=you@example.com bash deploy.sh" >&2
    exit 1
  fi
  if [ "${SKIP_BUILD:-0}" = "1" ]; then
    echo "The stack does not exist yet: run the first deployment without SKIP_BUILD" >&2
    exit 1
  fi
fi
if [ -n "${EMAIL:-}" ]; then PARAMS+=("AlertEmail=${EMAIL}"); fi

if [ "${SKIP_BUILD:-0}" != "1" ]; then
  TAG=$(date +%Y%m%d-%H%M%S)
  IMAGE="${REGISTRY}/${REPO}:${TAG}"
  aws ecr describe-repositories --region "${REGION}" --repository-names "${REPO}" >/dev/null 2>&1 \
    || aws ecr create-repository --region "${REGION}" --repository-name "${REPO}" >/dev/null
  aws ecr get-login-password --region "${REGION}" | docker login --username AWS --password-stdin "${REGISTRY}"
  mkdir -p model
  docker build --platform "${PLATFORM}" --provenance=false --sbom=false -t "${IMAGE}" .
  docker push "${IMAGE}"
  PARAMS+=("ImageUri=${IMAGE}")
fi

if [ "$#" -gt 0 ]; then PARAMS+=("$@"); fi   # macOS ships bash 3.2, picky with set -u

aws cloudformation deploy --region "${REGION}" --stack-name "${STACK}" \
  --template-file template.yaml --no-fail-on-empty-changeset \
  --parameter-overrides "${PARAMS[@]}"

aws cloudformation describe-stacks --region "${REGION}" --stack-name "${STACK}" \
  --query 'Stacks[0].Outputs' --output table
