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

checkpoint=''
case_report=''
output_dir=''
config='configs/default.yaml'
while (( $# > 0 )); do
  case "$1" in
    --checkpoint)
      (( $# >= 2 )) || { printf '%s\n' 'error: --checkpoint requires a path' >&2; exit 2; }
      checkpoint="$2"; shift 2;;
    --checkpoint=*) checkpoint="${1#--checkpoint=}"; shift;;
    --case-report)
      (( $# >= 2 )) || { printf '%s\n' 'error: --case-report requires a directory' >&2; exit 2; }
      case_report="$2"; shift 2;;
    --case-report=*) case_report="${1#--case-report=}"; shift;;
    --output-dir)
      (( $# >= 2 )) || { printf '%s\n' 'error: --output-dir requires a path' >&2; exit 2; }
      output_dir="$2"; shift 2;;
    --output-dir=*) output_dir="${1#--output-dir=}"; shift;;
    --config)
      (( $# >= 2 )) || { printf '%s\n' 'error: --config requires a path' >&2; exit 2; }
      config="$2"; shift 2;;
    --config=*) config="${1#--config=}"; shift;;
    *) printf 'error: unsupported comparison visualization option: %s\n' "$1" >&2; exit 2;;
  esac
done

if [[ -z "$checkpoint" || -z "$case_report" || -z "$output_dir" ]]; then
  printf '%s\n' 'error: --checkpoint, --case-report and --output-dir are required' >&2
  exit 2
fi
if [[ ! -f "$checkpoint" ]]; then
  printf 'error: input file does not exist: %s\n' "$checkpoint" >&2
  exit 2
fi
if [[ ! -d "$case_report" ]]; then
  printf 'error: case report directory does not exist: %s\n' "$case_report" >&2
  exit 2
fi
if [[ ! -f "$case_report/metadata.json" ]]; then
  printf 'error: case report metadata does not exist: %s/metadata.json\n' "$case_report" >&2
  exit 2
fi
if [[ -z "${UVDOWNSCALER_DATA_ROOT:-}" || ! -d "$UVDOWNSCALER_DATA_ROOT" ]]; then
  printf '%s\n' 'error: UVDOWNSCALER_DATA_ROOT must point to a directory' >&2
  exit 2
fi

uvdownscaler visualize-comparison \
  --config "$config" \
  --data-root "$UVDOWNSCALER_DATA_ROOT" \
  --checkpoint "$checkpoint" \
  --case-report "$case_report" \
  --output-dir "$output_dir"
