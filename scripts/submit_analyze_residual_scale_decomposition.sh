#!/usr/bin/env bash
set -euo pipefail

project_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
job_script="$project_dir/scripts/yhbatch_analyze_residual_scale_decomposition.sh"
invocation_dir="$(pwd -P)"
if [[ -z "${UVDOWNSCALER_DATA_ROOT:-}" && -f "$project_dir/.env" ]]; then
  set -a
  source "$project_dir/.env"
  set +a
fi

config="$project_dir/configs/default.yaml"
data_root="${UVDOWNSCALER_DATA_ROOT:-}"
checkpoint='outputs/deterministic-20261204-085311/checkpoints/deterministic.ckpt'
start=''
end=''
months='7,9'
threshold_mps='12.0'
epsilon='1.0e-8'
coordinate_space='target_normalized'
batch_size=''
limit=''

while (( $# > 0 )); do
  case "$1" in
    --config) (( $# >= 2 )) || { printf '%s\n' 'error: --config requires a path' >&2; exit 2; }; config="$2"; shift 2;;
    --config=*) config="${1#--config=}"; shift;;
    --data-root) (( $# >= 2 )) || { printf '%s\n' 'error: --data-root requires a path' >&2; exit 2; }; data_root="$2"; shift 2;;
    --data-root=*) data_root="${1#--data-root=}"; shift;;
    --checkpoint) (( $# >= 2 )) || { printf '%s\n' 'error: --checkpoint requires a path' >&2; exit 2; }; checkpoint="$2"; shift 2;;
    --checkpoint=*) checkpoint="${1#--checkpoint=}"; shift;;
    --start) (( $# >= 2 )) || { printf '%s\n' 'error: --start requires a date' >&2; exit 2; }; start="$2"; shift 2;;
    --start=*) start="${1#--start=}"; shift;;
    --end) (( $# >= 2 )) || { printf '%s\n' 'error: --end requires a date' >&2; exit 2; }; end="$2"; shift 2;;
    --end=*) end="${1#--end=}"; shift;;
    --months) (( $# >= 2 )) || { printf '%s\n' 'error: --months requires a value' >&2; exit 2; }; months="$2"; shift 2;;
    --months=*) months="${1#--months=}"; shift;;
    --threshold-mps) (( $# >= 2 )) || { printf '%s\n' 'error: --threshold-mps requires a value' >&2; exit 2; }; threshold_mps="$2"; shift 2;;
    --threshold-mps=*) threshold_mps="${1#--threshold-mps=}"; shift;;
    --epsilon) (( $# >= 2 )) || { printf '%s\n' 'error: --epsilon requires a value' >&2; exit 2; }; epsilon="$2"; shift 2;;
    --epsilon=*) epsilon="${1#--epsilon=}"; shift;;
    --coordinate-space) (( $# >= 2 )) || { printf '%s\n' 'error: --coordinate-space requires a value' >&2; exit 2; }; coordinate_space="$2"; shift 2;;
    --coordinate-space=*) coordinate_space="${1#--coordinate-space=}"; shift;;
    --batch-size) (( $# >= 2 )) || { printf '%s\n' 'error: --batch-size requires an integer' >&2; exit 2; }; batch_size="$2"; shift 2;;
    --batch-size=*) batch_size="${1#--batch-size=}"; shift;;
    --limit) (( $# >= 2 )) || { printf '%s\n' 'error: --limit requires an integer' >&2; exit 2; }; limit="$2"; shift 2;;
    --limit=*) limit="${1#--limit=}"; shift;;
    --output-dir|--output-dir=*) printf '%s\n' 'error: --output-dir is managed by this wrapper' >&2; exit 2;;
    --device|--device=*) printf '%s\n' 'error: --device is fixed to cuda by this wrapper' >&2; exit 2;;
    --) printf '%s\n' 'error: -- is not supported by this wrapper' >&2; exit 2;;
    *) printf 'error: unsupported analysis option: %s\n' "$1" >&2; exit 2;;
  esac
done

case "$coordinate_space" in
  target_normalized|physical|both) ;;
  *) printf 'error: unsupported coordinate space: %s\n' "$coordinate_space" >&2; exit 2;;
esac

[[ -n "$data_root" ]] || { printf '%s\n' 'error: UVDOWNSCALER_DATA_ROOT or --data-root is required' >&2; exit 2; }
[[ -d "$data_root" ]] || { printf 'error: data root is not a directory: %s\n' "$data_root" >&2; exit 2; }
data_root="$(cd "$data_root" && pwd -P)"
[[ "$config" = /* ]] || config="$invocation_dir/$config"
[[ -f "$config" ]] || { printf 'error: config is not a file: %s\n' "$config" >&2; exit 2; }
[[ "$checkpoint" = /* ]] || checkpoint="$project_dir/$checkpoint"
[[ -f "$checkpoint" ]] || { printf 'error: checkpoint is not a file: %s\n' "$checkpoint" >&2; exit 2; }

outputs_dir="$project_dir/outputs"
mkdir -p "$outputs_dir"
outputs_dir="$(cd "$outputs_dir" && pwd -P)"
timestamp="$(date +%Y%m%d-%H%M%S)"
run_dir=''
for suffix in '' {1..99}; do
  candidate="$outputs_dir/residual-scale-diagnostic-$timestamp${suffix:+-$suffix}"
  if mkdir "$candidate" 2>/dev/null; then run_dir="$candidate"; break; fi
done
[[ -n "$run_dir" ]] || { printf 'error: could not create a unique run directory under %s\n' "$outputs_dir" >&2; exit 1; }
mkdir -p "$run_dir/logs" "$run_dir/results"
log_path="$run_dir/logs/yhbatch.log"
result_dir="$run_dir/results"

command=(
  yhbatch -p a800x_595 -G 1 -o "$log_path" "$job_script"
  --config "$config"
  --data-root "$data_root"
  --checkpoint "$checkpoint"
  --output-dir "$result_dir"
  --months "$months"
  --threshold-mps "$threshold_mps"
  --epsilon "$epsilon"
  --coordinate-space "$coordinate_space"
)
[[ -z "$start" ]] || command+=(--start "$start")
[[ -z "$end" ]] || command+=(--end "$end")
[[ -z "$batch_size" ]] || command+=(--batch-size "$batch_size")
[[ -z "$limit" ]] || command+=(--limit "$limit")

printf 'run directory: %s\n' "$run_dir"
printf 'result directory: %s\n' "$result_dir"
printf 'log path: %s\n' "$log_path"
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
