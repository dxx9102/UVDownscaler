#!/usr/bin/env bash
set -euo pipefail

project_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
job_script="$project_dir/scripts/evaluate_deterministic_yhbatch.sh"
invocation_dir="$(pwd -P)"

if [[ -z "${UVDOWNSCALER_DATA_ROOT:-}" && -f "$project_dir/.env" ]]; then
  set -a
  source "$project_dir/.env"
  set +a
fi
if [[ -z "${UVDOWNSCALER_DATA_ROOT:-}" ]]; then
  printf '%s\n' 'error: UVDOWNSCALER_DATA_ROOT is missing; set it or configure .env' >&2
  exit 2
fi
if [[ ! -d "$UVDOWNSCALER_DATA_ROOT" ]]; then
  printf 'error: UVDOWNSCALER_DATA_ROOT is not a directory: %s\n' "$UVDOWNSCALER_DATA_ROOT" >&2
  exit 2
fi
UVDOWNSCALER_DATA_ROOT="$(cd "$UVDOWNSCALER_DATA_ROOT" && pwd -P)"

checkpoint=''
forward=()
while (( $# > 0 )); do
  case "$1" in
    --checkpoint)
      (( $# >= 2 )) || { printf '%s\n' 'error: --checkpoint requires a path' >&2; exit 2; }
      checkpoint="$2"; shift 2;;
    --checkpoint=*) checkpoint="${1#--checkpoint=}"; shift;;
    --output|--output=*) printf '%s\n' 'error: --output is managed by the wrapper' >&2; exit 2;;
    --stage|--split|--device|--data-root|--)
      printf 'error: %s is fixed by the wrapper\n' "$1" >&2; exit 2;;
    --stage=*|--split=*|--device=*|--data-root=*|--set=data.root=*|--set=data.root)
      printf 'error: %s is fixed by the wrapper\n' "${1%%=*}" >&2; exit 2;;
    --set)
      (( $# >= 2 )) || { printf '%s\n' 'error: --set requires key=value' >&2; exit 2; }
      [[ "$2" != data.root=* ]] || { printf '%s\n' 'error: data.root is fixed by the wrapper' >&2; exit 2; }
      forward+=("$1" "$2"); shift 2;;
    --set=*)
      setting="${1#--set=}"
      [[ "$setting" != data.root=* ]] || { printf '%s\n' 'error: data.root is fixed by the wrapper' >&2; exit 2; }
      forward+=("$1"); shift;;
    --config)
      (( $# >= 2 )) || { printf '%s\n' 'error: --config requires a path' >&2; exit 2; }
      forward+=("$1" "$2"); shift 2;;
    --config=*) forward+=("$1"); shift;;
    --limit)
      (( $# >= 2 )) || { printf '%s\n' 'error: --limit requires an integer' >&2; exit 2; }
      forward+=("$1" "$2"); shift 2;;
    --limit=*) forward+=("$1"); shift;;
    *) printf 'error: unsupported evaluation option: %s\n' "$1" >&2; exit 2;;
  esac
done
if [[ -z "$checkpoint" ]]; then
  printf '%s\n' 'error: --checkpoint is required' >&2
  exit 2
fi
if [[ ! -f "$checkpoint" ]]; then
  printf 'error: checkpoint is not a file: %s\n' "$checkpoint" >&2
  exit 2
fi
checkpoint="$(cd "$(dirname "$checkpoint")" && pwd -P)/$(basename "$checkpoint")"

for ((index = 0; index < ${#forward[@]}; index++)); do
  if [[ "${forward[index]}" == "--config" ]]; then
    ((index + 1 < ${#forward[@]})) || { printf '%s\n' 'error: --config requires a path' >&2; exit 2; }
    config_path="${forward[index + 1]}"
    [[ "$config_path" = /* ]] || config_path="$invocation_dir/$config_path"
    forward[index + 1]="$config_path"
  elif [[ "${forward[index]}" == --config=* ]]; then
    config_path="${forward[index]#--config=}"
    [[ "$config_path" = /* ]] || config_path="$invocation_dir/$config_path"
    forward[index]="--config=$config_path"
  fi
done

outputs_dir="$project_dir/outputs"
mkdir -p "$outputs_dir"
outputs_dir="$(cd "$outputs_dir" && pwd -P)"
timestamp="$(date +%Y%m%d-%H%M%S)"
run_dir=''
for suffix in '' {1..99}; do
  candidate="$outputs_dir/deterministic-evaluation-$timestamp${suffix:+-$suffix}"
  if mkdir "$candidate" 2>/dev/null; then run_dir="$candidate"; break; fi
done
if [[ -z "$run_dir" ]]; then
  printf 'error: could not create a unique run directory under %s\n' "$outputs_dir" >&2
  exit 1
fi
mkdir -p "$run_dir/logs" "$run_dir/metrics"
metrics="$run_dir/metrics/deterministic_test.json"
export UVDOWNSCALER_DATA_ROOT

printf 'run directory: %s\n' "$run_dir"
printf 'checkpoint: %s\n' "$checkpoint"
printf 'submitting: %s\n' "$job_script"
set +e
yhbatch -p a800x_595 -G 1 -o "$run_dir/logs/yhbatch.log" "$job_script" \
  --checkpoint "$checkpoint" --output "$metrics" "${forward[@]}"
submit_status=$?
set -e
printf 'metrics: %s\n' "$metrics"
printf 'submission exit status: %d\n' "$submit_status"
exit "$submit_status"
