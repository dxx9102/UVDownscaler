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
gdex_file=''
mask_file=''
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
    *) printf 'error: unsupported GDEX evaluation option: %s\n' "$1" >&2; exit 2;;
  esac
done

if [[ -z "$deterministic_checkpoint" || -z "$diffusion_checkpoint" || -z "$gdex_file" || -z "$mask_file" || -z "$start" || -z "$end" || -z "$output_dir" ]]; then
  printf '%s\n' 'error: checkpoints, GDEX file, mask file, --start, --end, and --output-dir are required' >&2
  exit 2
fi
for input_path in "$deterministic_checkpoint" "$diffusion_checkpoint" "$gdex_file" "$mask_file"; do
  if [[ ! -f "$input_path" ]]; then
    printf 'error: input is not a file: %s\n' "$input_path" >&2
    exit 2
  fi
done
if [[ ! -f "$config" ]]; then
  printf 'error: config is not a file: %s\n' "$config" >&2
  exit 2
fi
if [[ -z "${UVDOWNSCALER_DATA_ROOT:-}" || ! -d "$UVDOWNSCALER_DATA_ROOT" ]]; then
  printf '%s\n' 'error: UVDOWNSCALER_DATA_ROOT must point to a directory' >&2
  exit 2
fi

resolve_path() {
  local directory
  directory="$(cd -P -- "$(dirname -- "$1")" && pwd)" || return 1
  printf '%s/%s\n' "$directory" "$(basename -- "$1")"
}

deterministic_checkpoint="$(resolve_path "$deterministic_checkpoint")"
diffusion_checkpoint="$(resolve_path "$diffusion_checkpoint")"
gdex_file="$(resolve_path "$gdex_file")"
mask_file="$(resolve_path "$mask_file")"
mkdir -p "$output_dir/logs"
output_dir="$(cd -P -- "$output_dir" && pwd)"
UVDOWNSCALER_DATA_ROOT="$(cd -P -- "$UVDOWNSCALER_DATA_ROOT" && pwd)"
export UVDOWNSCALER_DATA_ROOT
timing="$output_dir/logs/timing.txt"

set +e
/usr/bin/time -f 'elapsed_seconds=%e\nuser_seconds=%U\nsystem_seconds=%S\nmax_rss_kb=%M' \
  -o "$timing" \
  uvdownscaler evaluate-gdex \
  --config "$config" \
  --data-root "$UVDOWNSCALER_DATA_ROOT" \
  --deterministic-checkpoint "$deterministic_checkpoint" \
  --diffusion-checkpoint "$diffusion_checkpoint" \
  --gdex-file "$gdex_file" \
  --mask-file "$mask_file" \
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
