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

deterministic_checkpoint=''
diffusion_checkpoint=''
start=''
end=''
output_dir=''
config='configs/default.yaml'
forward=()
while (( $# > 0 )); do
  case "$1" in
    --deterministic-checkpoint)
      (( $# >= 2 )) || { printf '%s\n' 'error: --deterministic-checkpoint requires a path' >&2; exit 2; }
      deterministic_checkpoint="$2"; shift 2;;
    --deterministic-checkpoint=*) deterministic_checkpoint="${1#--deterministic-checkpoint=}"; shift;;
    --diffusion-checkpoint)
      (( $# >= 2 )) || { printf '%s\n' 'error: --diffusion-checkpoint requires a path' >&2; exit 2; }
      diffusion_checkpoint="$2"; shift 2;;
    --diffusion-checkpoint=*) diffusion_checkpoint="${1#--diffusion-checkpoint=}"; shift;;
    --start)
      (( $# >= 2 )) || { printf '%s\n' 'error: --start requires an ISO date or timestamp' >&2; exit 2; }
      start="$2"; shift 2;;
    --start=*) start="${1#--start=}"; shift;;
    --end)
      (( $# >= 2 )) || { printf '%s\n' 'error: --end requires an ISO date or timestamp' >&2; exit 2; }
      end="$2"; shift 2;;
    --end=*) end="${1#--end=}"; shift;;
    --output-dir)
      (( $# >= 2 )) || { printf '%s\n' 'error: --output-dir requires a path' >&2; exit 2; }
      output_dir="$2"; shift 2;;
    --output-dir=*) output_dir="${1#--output-dir=}"; shift;;
    --config)
      (( $# >= 2 )) || { printf '%s\n' 'error: --config requires a path' >&2; exit 2; }
      config="$2"; shift 2;;
    --config=*) config="${1#--config=}"; shift;;
    --limit)
      (( $# >= 2 )) || { printf '%s\n' 'error: --limit requires a positive integer' >&2; exit 2; }
      [[ "$2" =~ ^[1-9][0-9]*$ ]] || { printf '%s\n' 'error: --limit requires a positive integer' >&2; exit 2; }
      forward+=(--limit "$2"); shift 2;;
    --limit=*)
      value="${1#--limit=}"
      [[ "$value" =~ ^[1-9][0-9]*$ ]] || { printf '%s\n' 'error: --limit requires a positive integer' >&2; exit 2; }
      forward+=("$1"); shift;;
    --set)
      (( $# >= 2 )) || { printf '%s\n' 'error: --set requires key=value' >&2; exit 2; }
      [[ "$2" != data.root=* ]] || { printf '%s\n' 'error: data.root is fixed by this job' >&2; exit 2; }
      forward+=(--set "$2"); shift 2;;
    --set=*)
      setting="${1#--set=}"
      [[ "$setting" != data.root=* ]] || { printf '%s\n' 'error: data.root is fixed by this job' >&2; exit 2; }
      forward+=("$1"); shift;;
    --stage|--split|--device|--data-root|--)
      printf 'error: %s is fixed by this job\n' "$1" >&2; exit 2;;
    --stage=*|--split=*|--device=*|--data-root=*|--set=data.root=*|--set=data.root)
      printf 'error: %s is fixed by this job\n' "${1%%=*}" >&2; exit 2;;
    *) printf 'error: unsupported period evaluation option: %s\n' "$1" >&2; exit 2;;
  esac
done

if [[ -z "$deterministic_checkpoint" || -z "$diffusion_checkpoint" || -z "$start" || -z "$end" || -z "$output_dir" ]]; then
  printf '%s\n' 'error: checkpoints, --start, --end, and --output-dir are required' >&2
  exit 2
fi
if [[ ! -f "$deterministic_checkpoint" ]]; then
  printf 'error: deterministic checkpoint is not a file: %s\n' "$deterministic_checkpoint" >&2
  exit 2
fi
if [[ ! -f "$diffusion_checkpoint" ]]; then
  printf 'error: diffusion checkpoint is not a file: %s\n' "$diffusion_checkpoint" >&2
  exit 2
fi
if [[ -z "${UVDOWNSCALER_DATA_ROOT:-}" || ! -d "$UVDOWNSCALER_DATA_ROOT" ]]; then
  printf '%s\n' 'error: UVDOWNSCALER_DATA_ROOT must point to a directory' >&2
  exit 2
fi

deterministic_checkpoint="$(cd "$(dirname "$deterministic_checkpoint")" && pwd -P)/$(basename "$deterministic_checkpoint")"
diffusion_checkpoint="$(cd "$(dirname "$diffusion_checkpoint")" && pwd -P)/$(basename "$diffusion_checkpoint")"
mkdir -p "$output_dir/logs"
output_dir="$(cd "$output_dir" && pwd -P)"
timing="$output_dir/logs/timing.txt"

set +e
/usr/bin/time -f 'elapsed_seconds=%e\nuser_seconds=%U\nsystem_seconds=%S\nmax_rss_kb=%M' \
  -o "$timing" \
  uvdownscaler evaluate-period \
  --config "$config" \
  --data-root "$UVDOWNSCALER_DATA_ROOT" \
  --deterministic-checkpoint "$deterministic_checkpoint" \
  --diffusion-checkpoint "$diffusion_checkpoint" \
  --start "$start" \
  --end "$end" \
  --output-dir "$output_dir" \
  --device cuda \
  "${forward[@]}"
status=$?
set -e
if [[ -f "$timing" ]]; then
  cat "$timing"
fi
exit "$status"
