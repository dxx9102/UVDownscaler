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

checkpoint=''
metrics=''
output_dir=''
config='configs/default.yaml'
forward=()
while (( $# > 0 )); do
  case "$1" in
    --checkpoint)
      (( $# >= 2 )) || { printf '%s\n' 'error: --checkpoint requires a path' >&2; exit 2; }
      checkpoint="$2"; shift 2;;
    --checkpoint=*) checkpoint="${1#--checkpoint=}"; shift;;
    --metrics-json)
      (( $# >= 2 )) || { printf '%s\n' 'error: --metrics-json requires a path' >&2; exit 2; }
      metrics="$2"; shift 2;;
    --metrics-json=*) metrics="${1#--metrics-json=}"; shift;;
    --output-dir)
      (( $# >= 2 )) || { printf '%s\n' 'error: --output-dir requires a path' >&2; exit 2; }
      output_dir="$2"; shift 2;;
    --output-dir=*) output_dir="${1#--output-dir=}"; shift;;
    --config)
      (( $# >= 2 )) || { printf '%s\n' 'error: --config requires a path' >&2; exit 2; }
      config="$2"; shift 2;;
    --config=*) config="${1#--config=}"; shift;;
    --limit)
      (( $# >= 2 )) || { printf '%s\n' 'error: --limit requires an integer' >&2; exit 2; }
      forward+=("$1" "$2"); shift 2;;
    --limit=*) forward+=("$1"); shift;;
    *) printf 'error: unsupported visualization option: %s\n' "$1" >&2; exit 2;;
  esac
done

if [[ -z "$checkpoint" || -z "$metrics" || -z "$output_dir" ]]; then
  printf '%s\n' 'error: --checkpoint, --metrics-json and --output-dir are required' >&2
  exit 2
fi
for input_path in "$checkpoint" "$metrics"; do
  if [[ ! -f "$input_path" ]]; then
    printf 'error: input file does not exist: %s\n' "$input_path" >&2
    exit 2
  fi
done
if [[ -z "${UVDOWNSCALER_DATA_ROOT:-}" || ! -d "$UVDOWNSCALER_DATA_ROOT" ]]; then
  printf '%s\n' 'error: UVDOWNSCALER_DATA_ROOT must point to a directory' >&2
  exit 2
fi

uvdownscaler visualize-deterministic \
  --config "$config" \
  --data-root "$UVDOWNSCALER_DATA_ROOT" \
  --checkpoint "$checkpoint" \
  --metrics-json "$metrics" \
  --output-dir "$output_dir" \
  "${forward[@]}"
