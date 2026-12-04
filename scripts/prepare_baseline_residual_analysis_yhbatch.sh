#!/usr/bin/env bash
set -euo pipefail

project_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
job_script="$project_dir/scripts/analyze_baseline_residuals_yhbatch.sh"
invocation_dir="$(pwd -P)"
if [[ -z "${UVDOWNSCALER_DATA_ROOT:-}" && -f "$project_dir/.env" ]]; then
  set -a; source "$project_dir/.env"; set +a
fi

config='configs/default.yaml'
config_explicit=0
data_root="${UVDOWNSCALER_DATA_ROOT:-}"
limit=''
forward=()
while (( $# > 0 )); do
  case "$1" in
    --config) (( $# >= 2 )) || { printf '%s\n' 'error: --config requires a path' >&2; exit 2; }; config="$2"; config_explicit=1; shift 2;;
    --config=*) config="${1#--config=}"; config_explicit=1; shift;;
    --data-root) (( $# >= 2 )) || { printf '%s\n' 'error: --data-root requires a path' >&2; exit 2; }; data_root="$2"; shift 2;;
    --data-root=*) data_root="${1#--data-root=}"; shift;;
    --limit) (( $# >= 2 )) || { printf '%s\n' 'error: --limit requires an integer' >&2; exit 2; }; limit="$2"; shift 2;;
    --limit=*) limit="${1#--limit=}"; shift;;
    --set) (( $# >= 2 )) || { printf '%s\n' 'error: --set requires key=value' >&2; exit 2; }; forward+=("$1" "$2"); shift 2;;
    --set=*) forward+=("$1"); shift;;
    --output-dir|--output-dir=*) printf '%s\n' 'error: --output-dir is managed by the wrapper' >&2; exit 2;;
    *) printf 'error: unsupported analysis option: %s\n' "$1" >&2; exit 2;;
  esac
done

[[ -n "$data_root" ]] || { printf '%s\n' 'error: UVDOWNSCALER_DATA_ROOT or --data-root is required' >&2; exit 2; }
[[ -d "$data_root" ]] || { printf 'error: data root is not a directory: %s\n' "$data_root" >&2; exit 2; }
data_root="$(cd "$data_root" && pwd -P)"
if [[ "$config" != /* ]]; then
  if (( config_explicit )); then config="$invocation_dir/$config"; else config="$project_dir/$config"; fi
fi

outputs_dir="$project_dir/outputs"
mkdir -p "$outputs_dir"
outputs_dir="$(cd "$outputs_dir" && pwd -P)"
timestamp="$(date +%Y%m%d-%H%M%S)"
run_dir=''
for suffix in '' {1..99}; do
  candidate="$outputs_dir/baseline-residual-analysis-$timestamp${suffix:+-$suffix}"
  if mkdir "$candidate" 2>/dev/null; then run_dir="$candidate"; break; fi
done
[[ -n "$run_dir" ]] || { printf 'error: could not create a unique run directory under %s\n' "$outputs_dir" >&2; exit 1; }
mkdir -p "$run_dir/logs" "$run_dir/results"
log_path="$run_dir/logs/yhbatch.log"
result_dir="$run_dir/results"
partition="${UVDOWNSCALER_CPU_PARTITION:-a800x_595}"

printf 'run directory: %s\n' "$run_dir"
printf 'result directory: %s\n' "$result_dir"
printf 'log path: %s\n' "$log_path"
command=(yhbatch -p "$partition" -G 1 -o "$log_path" "$job_script"
  --config "$config" --data-root "$data_root" --output-dir "$result_dir")
if [[ -n "$limit" ]]; then command+=(--limit "$limit"); fi
command+=("${forward[@]}")

printf '%s\n' 'yhbatch command:'
printf '%q ' "${command[@]}"
printf '\n'
set +e
"${command[@]}"
submit_status=$?
set -e
if (( submit_status == 0 )); then
  printf '%s\n' 'yhbatch submission completed successfully.'
else
  printf 'yhbatch submission failed with exit code %d.\n' "$submit_status" >&2
fi
exit "$submit_status"
