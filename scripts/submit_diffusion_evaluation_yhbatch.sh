#!/usr/bin/env bash
set -euo pipefail
project_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
job_script="$project_dir/scripts/evaluate_diffusion_yhbatch.sh"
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
checkpoint=''; split='test'; forward=()
while (( $# > 0 )); do
  case "$1" in
    --checkpoint) (( $# >= 2 )) || { printf '%s\n' 'error: --checkpoint requires a path' >&2; exit 2; }; checkpoint="$2"; shift 2;;
    --checkpoint=*) checkpoint="${1#--checkpoint=}"; shift;;
    --split) (( $# >= 2 )) || { printf '%s\n' 'error: --split requires val or test' >&2; exit 2; }; split="$2"; shift 2;;
    --split=*) split="${1#--split=}"; shift;;
    --limit)
      (( $# >= 2 )) || { printf '%s\n' 'error: --limit requires a positive integer' >&2; exit 2; }
      [[ "$2" =~ ^[1-9][0-9]*$ ]] || { printf '%s\n' 'error: --limit requires a positive integer' >&2; exit 2; }
      forward+=(--limit "$2")
      shift 2
      ;;
    --limit=*) value="${1#--limit=}"; [[ "$value" =~ ^[1-9][0-9]*$ ]] || { printf '%s\n' 'error: --limit requires a positive integer' >&2; exit 2; }; forward+=("$1"); shift;;
    --set)
      (( $# >= 2 )) || { printf '%s\n' 'error: --set requires key=value' >&2; exit 2; }
      [[ "$2" != data.root=* ]] || { printf '%s\n' 'error: data.root is fixed by the wrapper' >&2; exit 2; }
      forward+=(--set "$2")
      shift 2
      ;;
    --set=*) setting="${1#--set=}"; [[ "$setting" != data.root=* ]] || { printf '%s\n' 'error: data.root is fixed by the wrapper' >&2; exit 2; }; forward+=("$1"); shift;;
    --config) (( $# >= 2 )) || { printf '%s\n' 'error: --config requires a path' >&2; exit 2; }; forward+=(--config "$2"); shift 2;;
    --config=*) forward+=("$1"); shift;;
    --output|--output=*) printf '%s\n' 'error: --output is managed by the wrapper' >&2; exit 2;;
    --stage|--device|--data-root|--timing|--) printf 'error: %s is fixed by the wrapper\n' "$1" >&2; exit 2;;
    --stage=*|--device=*|--data-root=*|--timing=*|--set=data.root=*|--set=data.root) printf 'error: %s is fixed by the wrapper\n' "${1%%=*}" >&2; exit 2;;
    *) printf 'error: unsupported diffusion evaluation option: %s\n' "$1" >&2; exit 2;;
  esac
done
[[ "$split" == val || "$split" == test ]] || { printf 'error: --split must be val or test: %s\n' "$split" >&2; exit 2; }
[[ -n "$checkpoint" ]] || { printf '%s\n' 'error: --checkpoint is required' >&2; exit 2; }
[[ -f "$checkpoint" ]] || { printf 'error: checkpoint is not a file: %s\n' "$checkpoint" >&2; exit 2; }
checkpoint="$(cd "$(dirname "$checkpoint")" && pwd -P)/$(basename "$checkpoint")"
for ((index = 0; index < ${#forward[@]}; index++)); do
  if [[ "${forward[index]}" == --config ]]; then
    ((index + 1 < ${#forward[@]})) || { printf '%s\n' 'error: --config requires a path' >&2; exit 2; }
    value="${forward[index + 1]}"; [[ "$value" = /* ]] || value="$invocation_dir/$value"; forward[index + 1]="$value"
  elif [[ "${forward[index]}" == --config=* ]]; then
    value="${forward[index]#--config=}"; [[ "$value" = /* ]] || value="$invocation_dir/$value"; forward[index]="--config=$value"
  fi
done
outputs_dir="$project_dir/outputs"
mkdir -p "$outputs_dir"
outputs_dir="$(cd "$outputs_dir" && pwd -P)"
timestamp="$(date +%Y%m%d-%H%M%S)"
run_dir=''
for suffix in '' {1..99}; do
  candidate="$outputs_dir/diffusion-evaluation-$timestamp${suffix:+-$suffix}"
  if mkdir "$candidate" 2>/dev/null; then run_dir="$candidate"; break; fi
done
if [[ -z "$run_dir" ]]; then
  printf 'error: could not create a unique run directory under %s\n' "$outputs_dir" >&2
  exit 1
fi
mkdir -p "$run_dir/logs" "$run_dir/metrics"
metrics="$run_dir/metrics/diffusion_${split}.json"
timing="$run_dir/metrics/timing.txt"
export UVDOWNSCALER_DATA_ROOT
printf 'run directory: %s\ncheckpoint: %s\nsplit: %s\nsubmitting: %s\n' "$run_dir" "$checkpoint" "$split" "$job_script"
set +e
yhbatch \
  -p a800x_595 \
  -G 1 \
  -o "$run_dir/logs/yhbatch.log" \
  "$job_script" \
  --checkpoint "$checkpoint" \
  --split "$split" \
  --output "$metrics" \
  --timing "$timing" \
  "${forward[@]}"
submit_status=$?
set -e
printf 'metrics: %s\ntiming: %s\nsubmission exit status: %d\n' "$metrics" "$timing" "$submit_status"
exit "$submit_status"
