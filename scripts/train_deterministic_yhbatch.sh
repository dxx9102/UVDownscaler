#!/usr/bin/env bash
set -eo pipefail

cd /XYFS02/HDD_POOL/cmafj_klli/cmafj_klli_1/dx/UVDownscaler_main
source /XYFS02/HDD_POOL/cmafj_klli/cmafj_klli_1/dx/envs/uvdownscaler/bin/activate
set -u

project_dir="$(pwd -P)"
if [[ -z "${UVDOWNSCALER_DATA_ROOT:-}" && -f "$project_dir/.env" ]]; then
  set -a
  # .env is shell code; only source a file under the user's control.
  source "$project_dir/.env"
  set +a
fi

export PYTHONPATH="$project_dir/src${PYTHONPATH:+:$PYTHONPATH}"

if [[ -z "${UVDOWNSCALER_DATA_ROOT:-}" ]]; then
  printf '%s\n' \
    'error: UVDOWNSCALER_DATA_ROOT is missing; copy .env.example to .env and set the data directory' >&2
  exit 2
fi

uvdownscaler train \
  --config configs/default.yaml \
  --data-root "$UVDOWNSCALER_DATA_ROOT" \
  --stage deterministic \
  "$@"
