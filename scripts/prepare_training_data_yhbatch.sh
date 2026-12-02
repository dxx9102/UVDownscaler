#!/usr/bin/env bash
set -eo pipefail

cd /XYFS02/HDD_POOL/cmafj_klli/cmafj_klli_1/dx/UVDownscaler_main
source /XYFS02/HDD_POOL/cmafj_klli/cmafj_klli_1/dx/envs/uvdownscaler/bin/activate
set -u

project_dir="$(pwd -P)"
force=0
report_path=''

usage() {
  cat <<'EOF'
Usage: scripts/prepare_training_data_yhbatch.sh [--force] [--report PATH]

Run a full inspect-data scan, save a unique JSON report, then prepare the
statistics cache configured in configs/default.yaml. This script does not
submit a job. Review the report's missing counts before submitting training.
EOF
}

while (($#)); do
  case "$1" in
    --force)
      force=1
      shift
      ;;
    --report)
      if (($# < 2)) || [[ -z "$2" ]]; then
        printf '%s\n' 'error: --report requires a path' >&2
        exit 2
      fi
      report_path="$2"
      shift 2
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      printf 'error: unknown argument: %s\n' "$1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

if [[ -z "${UVDOWNSCALER_DATA_ROOT:-}" && -f "$project_dir/.env" ]]; then
  set -a
  # .env is shell code; only source a file under the user's control.
  source "$project_dir/.env"
  set +a
fi

if [[ -z "${UVDOWNSCALER_DATA_ROOT:-}" ]]; then
  printf '%s\n' \
    'error: UVDOWNSCALER_DATA_ROOT is missing; copy .env.example to .env and set the data directory' >&2
  exit 2
fi
if [[ ! -d "$UVDOWNSCALER_DATA_ROOT" ]]; then
  printf 'error: UVDOWNSCALER_DATA_ROOT is not a directory: %s\n' \
    "$UVDOWNSCALER_DATA_ROOT" >&2
  exit 2
fi
UVDOWNSCALER_DATA_ROOT="$(cd "$UVDOWNSCALER_DATA_ROOT" && pwd -P)"
export UVDOWNSCALER_DATA_ROOT

# Ensure the console entry point imports this checkout even if the environment
# also contains another installed UVDownscaler version.
export PYTHONPATH="$project_dir/src${PYTHONPATH:+:$PYTHONPATH}"

if [[ -z "$report_path" ]]; then
  report_root="$project_dir/outputs/inspection"
  mkdir -p "$report_root"
  timestamp="$(date +%Y%m%d-%H%M%S)"
  for suffix in '' {1..99}; do
    candidate="$report_root/data-check-$timestamp${suffix:+-$suffix}"
    if mkdir "$candidate" 2>/dev/null; then
      report_path="$candidate/inspect.json"
      break
    fi
  done
  if [[ -z "$report_path" ]]; then
    printf 'error: could not create a unique report directory under %s\n' "$report_root" >&2
    exit 1
  fi
else
  if [[ "$report_path" != /* ]]; then
    report_path="$project_dir/$report_path"
  fi
  if [[ -e "$report_path" ]]; then
    printf 'error: refusing to overwrite existing report: %s\n' "$report_path" >&2
    exit 2
  fi
  mkdir -p "$(dirname "$report_path")"
fi

printf 'data root: %s\n' "$UVDOWNSCALER_DATA_ROOT"
printf 'inspection report: %s\n' "$report_path"
uvdownscaler inspect-data \
  --config configs/default.yaml \
  --data-root "$UVDOWNSCALER_DATA_ROOT" \
  --output "$report_path"

printf '%s\n' \
  'Inspection completed. Review the report, especially non-zero missing counts, before submitting training.'
statistics_args=(
  prepare-statistics
  --config configs/default.yaml
  --data-root "$UVDOWNSCALER_DATA_ROOT"
)
if ((force)); then
  statistics_args+=(--force)
fi
uvdownscaler "${statistics_args[@]}"
