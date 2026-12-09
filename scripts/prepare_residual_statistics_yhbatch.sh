#!/usr/bin/env bash
set -eo pipefail

cd /XYFS02/HDD_POOL/cmafj_klli/cmafj_klli_1/dx/UVDownscaler_main
source /XYFS02/HDD_POOL/cmafj_klli/cmafj_klli_1/dx/envs/uvdownscaler/bin/activate
set -u

project_dir="$(pwd -P)"
if [[ -z "${UVDOWNSCALER_DATA_ROOT:-}" && -f "$project_dir/.env" ]]; then
  set -a
  source "$project_dir/.env"
  set +a
fi
export PYTHONPATH="$project_dir/src${PYTHONPATH:+:$PYTHONPATH}"

uvdownscaler prepare-residual-statistics "$@"
