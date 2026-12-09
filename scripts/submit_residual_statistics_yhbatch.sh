#!/usr/bin/env bash
set -euo pipefail

project_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
job_script="$project_dir/scripts/prepare_residual_statistics_yhbatch.sh"
invocation_dir="$(pwd -P)"

if [[ -z "${UVDOWNSCALER_DATA_ROOT:-}" && -f "$project_dir/.env" ]]; then
  set -a
  # .env is shell code; only source a file under the user's control.
  source "$project_dir/.env"
  set +a
fi

config='configs/default.yaml'
config_explicit=0
data_root="${UVDOWNSCALER_DATA_ROOT:-}"
checkpoint=''
forward=()
while (( $# > 0 )); do
  case "$1" in
    --config)
      (( $# >= 2 )) || { printf '%s\n' 'error: --config requires a path' >&2; exit 2; }
      config="$2"; config_explicit=1; shift 2;;
    --config=*) config="${1#--config=}"; config_explicit=1; shift;;
    --data-root)
      (( $# >= 2 )) || { printf '%s\n' 'error: --data-root requires a path' >&2; exit 2; }
      data_root="$2"; shift 2;;
    --data-root=*) data_root="${1#--data-root=}"; shift;;
    --checkpoint)
      (( $# >= 2 )) || { printf '%s\n' 'error: --checkpoint requires a path' >&2; exit 2; }
      checkpoint="$2"; shift 2;;
    --checkpoint=*) checkpoint="${1#--checkpoint=}"; shift;;
    --set)
      (( $# >= 2 )) || { printf '%s\n' 'error: --set requires key=value' >&2; exit 2; }
      [[ "$2" == *=* && -n "${2%%=*}" ]] || { printf '%s\n' 'error: --set requires key=value' >&2; exit 2; }
      forward+=(--set "$2"); shift 2;;
    --set=*)
      setting="${1#--set=}"
      [[ "$setting" == *=* && -n "${setting%%=*}" ]] || { printf '%s\n' 'error: --set requires key=value' >&2; exit 2; }
      forward+=(--set "$setting"); shift;;
    --force) forward+=(--force); shift;;
    --) printf '%s\n' 'error: -- is not supported by the submission wrapper' >&2; exit 2;;
    *) printf 'error: unsupported residual-statistics option: %s\n' "$1" >&2; exit 2;;
  esac
done

[[ -n "$data_root" ]] || { printf '%s\n' 'error: UVDOWNSCALER_DATA_ROOT or --data-root is required' >&2; exit 2; }
[[ -d "$data_root" ]] || { printf 'error: data root is not a directory: %s\n' "$data_root" >&2; exit 2; }
data_root="$(cd "$data_root" && pwd -P)"
[[ -n "$checkpoint" ]] || { printf '%s\n' 'error: --checkpoint is required' >&2; exit 2; }
[[ -f "$checkpoint" ]] || { printf 'error: checkpoint is not a file: %s\n' "$checkpoint" >&2; exit 2; }
checkpoint="$(cd "$(dirname "$checkpoint")" && pwd -P)/$(basename "$checkpoint")"
if [[ "$config" != /* ]]; then
  if (( config_explicit )); then config="$invocation_dir/$config"; else config="$project_dir/$config"; fi
fi

outputs_dir="$project_dir/outputs"
mkdir -p "$outputs_dir"
outputs_dir="$(cd "$outputs_dir" && pwd -P)"
timestamp="$(date +%Y%m%d-%H%M%S)"
run_dir=''
for suffix in '' {1..99}; do
  candidate="$outputs_dir/residual-statistics-$timestamp${suffix:+-$suffix}"
  if mkdir "$candidate" 2>/dev/null; then run_dir="$candidate"; break; fi
done
[[ -n "$run_dir" ]] || { printf 'error: could not create a unique run directory under %s\n' "$outputs_dir" >&2; exit 1; }
mkdir -p "$run_dir/logs"
log_path="$run_dir/logs/yhbatch.log"

printf 'run directory: %s\n' "$run_dir"
printf 'data root: %s\n' "$data_root"
printf 'checkpoint: %s\n' "$checkpoint"

command=(yhbatch -p a800x_595 -G 1 -o "$log_path" "$job_script"
  --config "$config" --data-root "$data_root" --checkpoint "$checkpoint")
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
