#!/usr/bin/env bash
set -eo pipefail

cd /XYFS02/HDD_POOL/cmafj_klli/cmafj_klli_1/dx/UVDownscaler_main
source /XYFS02/HDD_POOL/cmafj_klli/cmafj_klli_1/dx/envs/uvdownscaler/bin/activate
set -u

project_dir="$(pwd -P)"
if [[ -z "${UVDOWNSCALER_DATA_ROOT:-}" && -f "$project_dir/.env" ]]; then
  set -a; source "$project_dir/.env"; set +a
fi
export PYTHONPATH="$project_dir/src${PYTHONPATH:+:$PYTHONPATH}"

config='configs/default.yaml'
data_root="${UVDOWNSCALER_DATA_ROOT:-}"
output_dir=''
limit=''
forward=()
while (( $# > 0 )); do
  case "$1" in
    --config) (( $# >= 2 )) || { printf '%s\n' 'error: --config requires a path' >&2; exit 2; }; config="$2"; shift 2;;
    --config=*) config="${1#--config=}"; shift;;
    --data-root) (( $# >= 2 )) || { printf '%s\n' 'error: --data-root requires a path' >&2; exit 2; }; data_root="$2"; shift 2;;
    --data-root=*) data_root="${1#--data-root=}"; shift;;
    --output-dir) (( $# >= 2 )) || { printf '%s\n' 'error: --output-dir requires a path' >&2; exit 2; }; output_dir="$2"; shift 2;;
    --output-dir=*) output_dir="${1#--output-dir=}"; shift;;
    --limit) (( $# >= 2 )) || { printf '%s\n' 'error: --limit requires an integer' >&2; exit 2; }; limit="$2"; shift 2;;
    --limit=*) limit="${1#--limit=}"; shift;;
    --set) (( $# >= 2 )) || { printf '%s\n' 'error: --set requires key=value' >&2; exit 2; }; forward+=("$1" "$2"); shift 2;;
    --set=*) forward+=("$1"); shift;;
    --) printf '%s\n' 'error: -- is not supported by this job' >&2; exit 2;;
    *) printf 'error: unsupported analysis option: %s\n' "$1" >&2; exit 2;;
  esac
done

[[ -n "$data_root" ]] || { printf '%s\n' 'error: UVDOWNSCALER_DATA_ROOT or --data-root is required' >&2; exit 2; }
[[ -d "$data_root" ]] || { printf 'error: data root is not a directory: %s\n' "$data_root" >&2; exit 2; }
[[ -n "$output_dir" ]] || { printf '%s\n' 'error: --output-dir is required' >&2; exit 2; }
mkdir -p "$output_dir"

command=(uvdownscaler analyze-baseline-residuals --config "$config" --data-root "$data_root" --output-dir "$output_dir")
if [[ -n "$limit" ]]; then command+=(--limit "$limit"); fi
command+=("${forward[@]}")
"${command[@]}"
