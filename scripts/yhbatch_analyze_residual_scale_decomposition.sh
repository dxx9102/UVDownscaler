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

config='configs/default.yaml'
data_root="${UVDOWNSCALER_DATA_ROOT:-}"
checkpoint=''
output_dir=''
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
    --output-dir) (( $# >= 2 )) || { printf '%s\n' 'error: --output-dir requires a path' >&2; exit 2; }; output_dir="$2"; shift 2;;
    --output-dir=*) output_dir="${1#--output-dir=}"; shift;;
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
    --device|--device=*) printf '%s\n' 'error: --device is fixed to cuda by this job' >&2; exit 2;;
    --) printf '%s\n' 'error: -- is not supported by this job' >&2; exit 2;;
    *) printf 'error: unsupported analysis option: %s\n' "$1" >&2; exit 2;;
  esac
done

case "$coordinate_space" in
  target_normalized|physical|both) ;;
  *) printf 'error: unsupported coordinate space: %s\n' "$coordinate_space" >&2; exit 2;;
esac

[[ -n "$data_root" ]] || { printf '%s\n' 'error: UVDOWNSCALER_DATA_ROOT or --data-root is required' >&2; exit 2; }
[[ -d "$data_root" ]] || { printf 'error: data root is not a directory: %s\n' "$data_root" >&2; exit 2; }
[[ -f "$checkpoint" ]] || { printf 'error: checkpoint is not a file: %s\n' "$checkpoint" >&2; exit 2; }
[[ -n "$output_dir" ]] || { printf '%s\n' 'error: --output-dir is required' >&2; exit 2; }
mkdir -p "$output_dir"

status_file="$output_dir/status.txt"
finish() {
  local exit_status=$?
  if (( exit_status == 0 )); then
    printf 'status=complete\ncheckpoint=%s\noutput_dir=%s\n' "$checkpoint" "$output_dir" > "$status_file"
  else
    printf 'status=failed\nexit_status=%d\ncheckpoint=%s\noutput_dir=%s\n' "$exit_status" "$checkpoint" "$output_dir" > "$status_file"
  fi
  exit "$exit_status"
}
trap finish EXIT
printf 'status=running\ncheckpoint=%s\noutput_dir=%s\n' "$checkpoint" "$output_dir" > "$status_file"

command=(
  python "$project_dir/scripts/analyze_residual_scale_decomposition.py"
  --config "$config"
  --data-root "$data_root"
  --checkpoint "$checkpoint"
  --output-dir "$output_dir"
  --months "$months"
  --threshold-mps "$threshold_mps"
  --epsilon "$epsilon"
  --coordinate-space "$coordinate_space"
  --device cuda
)
[[ -z "$start" ]] || command+=(--start "$start")
[[ -z "$end" ]] || command+=(--end "$end")
[[ -z "$batch_size" ]] || command+=(--batch-size "$batch_size")
[[ -z "$limit" ]] || command+=(--limit "$limit")
"${command[@]}"
