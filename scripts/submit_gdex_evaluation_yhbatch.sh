#!/usr/bin/env bash
set -euo pipefail

project_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
job_script="$project_dir/scripts/evaluate_gdex_yhbatch.sh"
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
UVDOWNSCALER_DATA_ROOT="$(cd -P -- "$UVDOWNSCALER_DATA_ROOT" && pwd)"

deterministic_checkpoint=''
diffusion_checkpoint=''
gdex_file=''
mask_file=''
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
    --gdex-file)
      (( $# >= 2 )) || { printf '%s\n' 'error: --gdex-file requires a path' >&2; exit 2; }
      gdex_file="$2"; shift 2;;
    --gdex-file=*) gdex_file="${1#--gdex-file=}"; shift;;
    --mask-file)
      (( $# >= 2 )) || { printf '%s\n' 'error: --mask-file requires a path' >&2; exit 2; }
      mask_file="$2"; shift 2;;
    --mask-file=*) mask_file="${1#--mask-file=}"; shift;;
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
    *) printf 'error: unsupported GDEX evaluation option: %s\n' "$1" >&2; exit 2;;
  esac
done

if [[ -z "$deterministic_checkpoint" || -z "$diffusion_checkpoint" || -z "$gdex_file" || -z "$mask_file" || -z "$start" || -z "$end" ]]; then
  printf '%s\n' 'error: checkpoints, GDEX file, mask file, --start, and --end are required' >&2
  exit 2
fi

resolve_file_path() {
  local candidate="$1"
  local label="$2"
  if [[ "$candidate" != /* ]]; then
    candidate="$invocation_dir/$candidate"
  fi
  if [[ ! -f "$candidate" ]]; then
    printf 'error: %s is not a file: %s\n' "$label" "$1" >&2
    exit 2
  fi
  local directory
  directory="$(cd -P -- "$(dirname -- "$candidate")" && pwd)"
  printf '%s/%s\n' "$directory" "$(basename -- "$candidate")"
}

deterministic_checkpoint="$(resolve_file_path "$deterministic_checkpoint" 'deterministic checkpoint')"
diffusion_checkpoint="$(resolve_file_path "$diffusion_checkpoint" 'diffusion checkpoint')"
gdex_file="$(resolve_file_path "$gdex_file" 'GDEX file')"
mask_file="$(resolve_file_path "$mask_file" 'mask file')"
if [[ -z "$config" ]]; then
  config="$project_dir/configs/default.yaml"
fi
config="$(resolve_file_path "$config" 'config')"

reports_dir="$project_dir/reports"
mkdir -p "$reports_dir"
reports_dir="$(cd -P -- "$reports_dir" && pwd)"
timestamp="$(date +%Y%m%d-%H%M%S)"
run_dir=''
for suffix in '' {1..99}; do
  candidate="$reports_dir/gdex-evaluation-$timestamp${suffix:+-$suffix}"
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
printf 'GDEX file: %s\n' "$gdex_file"
printf 'mask file: %s\n' "$mask_file"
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
  --gdex-file "$gdex_file" \
  --mask-file "$mask_file" \
  --start "$start" \
  --end "$end" \
  --output-dir "$run_dir" \
  --config "$config" \
  "${forward[@]}"
submit_status=$?
set -e
printf 'submission exit status: %d\n' "$submit_status"
exit "$submit_status"
