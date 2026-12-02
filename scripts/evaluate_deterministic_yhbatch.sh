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

if [[ -z "${UVDOWNSCALER_DATA_ROOT:-}" ]]; then
  printf '%s\n' 'error: UVDOWNSCALER_DATA_ROOT is missing' >&2
  exit 2
fi

checkpoint=''
metrics=''
config='configs/default.yaml'
forward=()
while (( $# > 0 )); do
  case "$1" in
    --checkpoint)
      (( $# >= 2 )) || { printf '%s\n' 'error: --checkpoint requires a path' >&2; exit 2; }
      checkpoint="$2"; shift 2;;
    --checkpoint=*) checkpoint="${1#--checkpoint=}"; shift;;
    --output)
      (( $# >= 2 )) || { printf '%s\n' 'error: --output requires a path' >&2; exit 2; }
      metrics="$2"; shift 2;;
    --output=*) metrics="${1#--output=}"; shift;;
    --config)
      (( $# >= 2 )) || { printf '%s\n' 'error: --config requires a path' >&2; exit 2; }
      config="$2"; shift 2;;
    --config=*) config="${1#--config=}"; shift;;
    --stage|--split|--device|--data-root)
      printf 'error: %s is fixed by this job\n' "$1" >&2; exit 2;;
    --stage=*|--split=*|--device=*|--data-root=*|--set=data.root=*|--set=data.root)
      printf 'error: %s is fixed by this job\n' "${1%%=*}" >&2; exit 2;;
    --set)
      (( $# >= 2 )) || { printf '%s\n' 'error: --set requires key=value' >&2; exit 2; }
      [[ "$2" != data.root=* ]] || { printf '%s\n' 'error: data.root is fixed by this job' >&2; exit 2; }
      forward+=("$1" "$2"); shift 2;;
    --set=*)
      setting="${1#--set=}"
      [[ "$setting" != data.root=* ]] || { printf '%s\n' 'error: data.root is fixed by this job' >&2; exit 2; }
      forward+=("$1"); shift;;
    --limit)
      (( $# >= 2 )) || { printf '%s\n' 'error: --limit requires an integer' >&2; exit 2; }
      forward+=("$1" "$2"); shift 2;;
    --limit=*) forward+=("$1"); shift;;
    --) printf '%s\n' 'error: -- is not supported by this job' >&2; exit 2;;
    *) printf 'error: unsupported evaluation option: %s\n' "$1" >&2; exit 2;;
  esac
done

if [[ -z "$checkpoint" || -z "$metrics" ]]; then
  printf '%s\n' 'error: --checkpoint and --output are required' >&2
  exit 2
fi
if [[ ! -f "$checkpoint" ]]; then
  printf 'error: checkpoint is not a file: %s\n' "$checkpoint" >&2
  exit 2
fi
if [[ ! -d "$UVDOWNSCALER_DATA_ROOT" ]]; then
  printf 'error: UVDOWNSCALER_DATA_ROOT is not a directory: %s\n' "$UVDOWNSCALER_DATA_ROOT" >&2
  exit 2
fi

uvdownscaler evaluate \
  --config "$config" \
  --data-root "$UVDOWNSCALER_DATA_ROOT" \
  --stage deterministic \
  --checkpoint "$checkpoint" \
  --split test \
  --device cuda \
  --output "$metrics" \
  "${forward[@]}"
