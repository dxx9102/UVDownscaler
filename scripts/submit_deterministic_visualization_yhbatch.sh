#!/usr/bin/env bash
set -euo pipefail

project_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
job_script="$project_dir/scripts/visualize_deterministic_yhbatch.sh"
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
    --metrics-json)
      (( $# >= 2 )) || { printf '%s\n' 'error: --metrics-json requires a path' >&2; exit 2; }
      metrics="$2"; shift 2;;
    --metrics-json=*) metrics="${1#--metrics-json=}"; shift;;
    --config)
      (( $# >= 2 )) || { printf '%s\n' 'error: --config requires a path' >&2; exit 2; }
      forward+=("$1" "$2"); shift 2;;
    --config=*) forward+=("$1"); shift;;
    --limit)
      (( $# >= 2 )) || { printf '%s\n' 'error: --limit requires an integer' >&2; exit 2; }
      forward+=("$1" "$2"); shift 2;;
    --limit=*) forward+=("$1"); shift;;
    --output-dir|--output-dir=*) printf '%s\n' 'error: --output-dir is managed by the wrapper' >&2; exit 2;;
    *) printf 'error: unsupported option: %s\n' "$1" >&2; exit 2;;
  esac
done
if [[ -z "$checkpoint" || ! -f "$checkpoint" ]]; then
  printf '%s\n' 'error: --checkpoint must name an existing file' >&2
  exit 2
fi
if [[ -z "$metrics" || ! -f "$metrics" ]]; then
  printf '%s\n' 'error: --metrics-json must name an existing file' >&2
  exit 2
fi
checkpoint="$(cd "$(dirname "$checkpoint")" && pwd -P)/$(basename "$checkpoint")"
metrics="$(cd "$(dirname "$metrics")" && pwd -P)/$(basename "$metrics")"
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

reports_dir="$project_dir/reports"
mkdir -p "$reports_dir"
timestamp="$(date +%Y%m%d-%H%M%S)"
run_dir=''
for suffix in '' {1..99}; do
  candidate="$reports_dir/deterministic-visualization-$timestamp${suffix:+-$suffix}"
  if mkdir "$candidate" 2>/dev/null; then run_dir="$candidate"; break; fi
done
if [[ -z "$run_dir" ]]; then
  printf 'error: could not create a unique run directory under %s\n' "$reports_dir" >&2
  exit 1
fi
mkdir -p "$run_dir/logs"
export UVDOWNSCALER_DATA_ROOT
printf 'run directory: %s\n' "$run_dir"
printf 'submitting: %s\n' "$job_script"
yhbatch -p a800x_595 -G 1 -o "$run_dir/logs/yhbatch.log" "$job_script" \
  --checkpoint "$checkpoint" --metrics-json "$metrics" --output-dir "$run_dir" "${forward[@]}"
