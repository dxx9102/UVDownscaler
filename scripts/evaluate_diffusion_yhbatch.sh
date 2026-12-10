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
checkpoint=''; metrics=''; timing=''; split='test'; forward=()
while (( $# > 0 )); do
  case "$1" in
    --checkpoint)
      (( $# >= 2 )) || { printf '%s\n' 'error: --checkpoint requires a path' >&2; exit 2; }
      checkpoint="$2"
      shift 2
      ;;
    --checkpoint=*) checkpoint="${1#--checkpoint=}"; shift;;
    --output)
      (( $# >= 2 )) || { printf '%s\n' 'error: --output requires a path' >&2; exit 2; }
      metrics="$2"
      shift 2
      ;;
    --output=*) metrics="${1#--output=}"; shift;;
    --timing)
      (( $# >= 2 )) || { printf '%s\n' 'error: --timing requires a path' >&2; exit 2; }
      timing="$2"
      shift 2
      ;;
    --timing=*) timing="${1#--timing=}"; shift;;
    --split)
      (( $# >= 2 )) || { printf '%s\n' 'error: --split requires val or test' >&2; exit 2; }
      split="$2"
      shift 2
      ;;
    --split=*) split="${1#--split=}"; shift;;
    --config)
      (( $# >= 2 )) || { printf '%s\n' 'error: --config requires a path' >&2; exit 2; }
      forward+=(--config "$2")
      shift 2
      ;;
    --config=*) forward+=("$1"); shift;;
    --limit)
      (( $# >= 2 )) || { printf '%s\n' 'error: --limit requires a positive integer' >&2; exit 2; }
      [[ "$2" =~ ^[1-9][0-9]*$ ]] || { printf '%s\n' 'error: --limit requires a positive integer' >&2; exit 2; }
      forward+=(--limit "$2")
      shift 2
      ;;
    --limit=*) value="${1#--limit=}"; [[ "$value" =~ ^[1-9][0-9]*$ ]] || { printf '%s\n' 'error: --limit requires a positive integer' >&2; exit 2; }; forward+=("$1"); shift;;
    --set)
      (( $# >= 2 )) || { printf '%s\n' 'error: --set requires key=value' >&2; exit 2; }
      [[ "$2" != data.root=* ]] || { printf '%s\n' 'error: data.root is fixed by this job' >&2; exit 2; }
      forward+=(--set "$2")
      shift 2
      ;;
    --set=*) setting="${1#--set=}"; [[ "$setting" != data.root=* ]] || { printf '%s\n' 'error: data.root is fixed by this job' >&2; exit 2; }; forward+=("$1"); shift;;
    --stage|--device|--data-root|--) printf 'error: %s is fixed by this job\n' "$1" >&2; exit 2;;
    --stage=*|--device=*|--data-root=*|--set=data.root=*|--set=data.root) printf 'error: %s is fixed by this job\n' "${1%%=*}" >&2; exit 2;;
    *) printf 'error: unsupported diffusion evaluation option: %s\n' "$1" >&2; exit 2;;
  esac
done
if [[ -z "$checkpoint" || -z "$metrics" || -z "$timing" ]]; then
  printf '%s\n' 'error: --checkpoint, --output, and --timing are required' >&2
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
if [[ "$split" != val && "$split" != test ]]; then
  printf 'error: --split must be val or test: %s\n' "$split" >&2
  exit 2
fi
mkdir -p "$(dirname "$metrics")" "$(dirname "$timing")"
set +e
/usr/bin/time -f 'elapsed_seconds=%e\nuser_seconds=%U\nsystem_seconds=%S\nmax_rss_kb=%M' \
  -o "$timing" \
  uvdownscaler evaluate \
  --config configs/default.yaml \
  --data-root "$UVDOWNSCALER_DATA_ROOT" \
  --stage diffusion \
  --checkpoint "$checkpoint" \
  --split "$split" \
  --device cuda \
  --output "$metrics" \
  "${forward[@]}"
status=$?
set -e
cat "$timing"
exit "$status"
