#!/usr/bin/env bash
set -euo pipefail

project_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
job_script="$project_dir/scripts/evaluate_period_yhbatch.sh"
invocation_dir="$(pwd -P)"
if [[ -z "${UVDOWNSCALER_DATA_ROOT:-}" && -f "$project_dir/.env" ]]; then
  set -a
  source "$project_dir/.env"
  set +a
fi
if [[ -z "${UVDOWNSCALER_DATA_ROOT:-}" || ! -d "$UVDOWNSCALER_DATA_ROOT" ]]; then
  printf '%s\n' 'error: UVDOWNSCALER_DATA_ROOT must point to a directory' >&2
  exit 2
fi
UVDOWNSCALER_DATA_ROOT="$(cd "$UVDOWNSCALER_DATA_ROOT" && pwd -P)"

deterministic_checkpoint=''
diffusion_checkpoint=''
start=''
end=''
config=''
forward=()
while (( $# > 0 )); do
  case "$1" in
    --deterministic-checkpoint)
      (( $# >= 2 )) || { printf '%s\n' 'error: --deterministic-checkpoint requires a path' >&2; exit 2; }
      deterministic_checkpoint="$2"; shift 2;;
    --deterministic-checkpoint=*)
      deterministic_checkpoint="${1#--deterministic-checkpoint=}"; shift;;
    --diffusion-checkpoint)
      (( $# >= 2 )) || { printf '%s\n' 'error: --diffusion-checkpoint requires a path' >&2; exit 2; }
      diffusion_checkpoint="$2"; shift 2;;
    --diffusion-checkpoint=*)
      diffusion_checkpoint="${1#--diffusion-checkpoint=}"; shift;;
    --start)
      (( $# >= 2 )) || { printf '%s\n' 'error: --start requires an ISO date or timestamp' >&2; exit 2; }
      start="$2"; shift 2;;
    --start=*) start="${1#--start=}"; shift;;
    --end)
      (( $# >= 2 )) || { printf '%s\n' 'error: --end requires an ISO date or timestamp' >&2; exit 2; }
      end="$2"; shift 2;;
    --end=*) end="${1#--end=}"; shift;;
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
      [[ "$2" != data.root=* ]] || { printf '%s\n' 'error: data.root is fixed by the wrapper' >&2; exit 2; }
      forward+=(--set "$2"); shift 2;;
    --set=*)
      setting="${1#--set=}"
      [[ "$setting" != data.root=* ]] || { printf '%s\n' 'error: data.root is fixed by the wrapper' >&2; exit 2; }
      forward+=("$1"); shift;;
    --output-dir|--output-dir=*)
      printf '%s\n' 'error: --output-dir is managed by the wrapper' >&2; exit 2;;
    --stage|--split|--device|--data-root|--)
      printf 'error: %s is fixed by the wrapper\n' "$1" >&2; exit 2;;
    --stage=*|--split=*|--device=*|--data-root=*|--set=data.root=*|--set=data.root)
      printf 'error: %s is fixed by the wrapper\n' "${1%%=*}" >&2; exit 2;;
    *) printf 'error: unsupported period evaluation option: %s\n' "$1" >&2; exit 2;;
  esac
done

if [[ -z "$deterministic_checkpoint" || -z "$diffusion_checkpoint" || -z "$start" || -z "$end" ]]; then
  printf '%s\n' 'error: both checkpoints, --start, and --end are required' >&2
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
if [[ -z "$config" ]]; then
  config="$project_dir/configs/default.yaml"
elif [[ "$config" != /* ]]; then
  config="$invocation_dir/$config"
fi
if [[ ! -f "$config" ]]; then
  printf 'error: config is not a file: %s\n' "$config" >&2
  exit 2
fi

deterministic_checkpoint="$(cd "$(dirname "$deterministic_checkpoint")" && pwd -P)/$(basename "$deterministic_checkpoint")"
diffusion_checkpoint="$(cd "$(dirname "$diffusion_checkpoint")" && pwd -P)/$(basename "$diffusion_checkpoint")"
config="$(cd "$(dirname "$config")" && pwd -P)/$(basename "$config")"

reports_dir="$project_dir/reports"
mkdir -p "$reports_dir"
reports_dir="$(cd "$reports_dir" && pwd -P)"
timestamp="$(date +%Y%m%d-%H%M%S)"
run_dir=''
for suffix in '' {1..99}; do
  candidate="$reports_dir/period-evaluation-$timestamp${suffix:+-$suffix}"
  if mkdir "$candidate" 2>/dev/null; then run_dir="$candidate"; break; fi
done
if [[ -z "$run_dir" ]]; then
  printf 'error: could not create a unique run directory under %s\n' "$reports_dir" >&2
  exit 1
fi
mkdir -p "$run_dir/logs"
export UVDOWNSCALER_DATA_ROOT

printf 'run directory: %s\n' "$run_dir"
printf 'deterministic checkpoint: %s\n' "$deterministic_checkpoint"
printf 'diffusion checkpoint: %s\n' "$diffusion_checkpoint"
printf 'period: [%s, %s)\n' "$start" "$end"
printf 'submitting: %s\n' "$job_script"
set +e
yhbatch \
  -p a800x_595 \
  -G 1 \
  -o "$run_dir/logs/yhbatch.log" \
  "$job_script" \
  --deterministic-checkpoint "$deterministic_checkpoint" \
  --diffusion-checkpoint "$diffusion_checkpoint" \
  --start "$start" \
  --end "$end" \
  --output-dir "$run_dir" \
  --config "$config" \
  "${forward[@]}"
submit_status=$?
set -e
printf 'submission exit status: %d\n' "$submit_status"
exit "$submit_status"
