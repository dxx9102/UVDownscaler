#!/usr/bin/env bash
set -euo pipefail

project_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
train_script="$project_dir/scripts/train_deterministic_yhbatch.sh"
outputs_dir="$project_dir/outputs"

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

# These values must be owned by this wrapper so every submission is isolated.
for ((index = 1; index <= $#; index++)); do
  argument="${!index}"
  if [[ "$argument" == "--" ]]; then
    printf '%s\n' 'error: -- is not supported by the submission wrapper' >&2
    exit 2
  elif [[ "$argument" == "--set" ]]; then
    next_index=$((index + 1))
    if ((next_index <= $#)); then
      setting="${!next_index}"
      setting_key="${setting%%=*}"
      case "$setting_key" in
        training.log_dir|training.checkpoint_dir|training.deterministic_checkpoint)
          printf 'error: %s is managed by the submission wrapper\n' "$setting_key" >&2
          exit 2
          ;;
      esac
    fi
  elif [[ "$argument" == --set=* ]]; then
    setting="${argument#--set=}"
    setting_key="${setting%%=*}"
    case "$setting_key" in
      training.log_dir|training.checkpoint_dir|training.deterministic_checkpoint)
        printf 'error: %s is managed by the submission wrapper\n' "$setting_key" >&2
        exit 2
        ;;
    esac
  fi
done

mkdir -p "$outputs_dir"
outputs_dir="$(cd "$outputs_dir" && pwd -P)"
timestamp="$(date +%Y%m%d-%H%M%S)"
run_dir=''
for suffix in '' {1..99}; do
  candidate="$outputs_dir/deterministic-$timestamp${suffix:+-$suffix}"
  if mkdir "$candidate" 2>/dev/null; then
    run_dir="$candidate"
    break
  fi
done
if [[ -z "$run_dir" ]]; then
  printf 'error: could not create a unique run directory under %s\n' "$outputs_dir" >&2
  exit 1
fi

log_dir="$run_dir/logs"
checkpoint_dir="$run_dir/checkpoints"
deterministic_checkpoint="$checkpoint_dir/deterministic.ckpt"
mkdir -p "$log_dir" "$checkpoint_dir"
log_path="$log_dir/yhbatch.log"
export UVDOWNSCALER_DATA_ROOT

printf 'run directory: %s\n' "$run_dir"
printf 'data root: %s\n' "$UVDOWNSCALER_DATA_ROOT"
printf 'submitting: %s\n' "$train_script"

set +e
yhbatch -p a800x_595 -G 1 -o "$log_path" "$train_script" "$@" \
  --set "training.log_dir=$log_dir" \
  --set "training.checkpoint_dir=$checkpoint_dir" \
  --set "training.deterministic_checkpoint=$deterministic_checkpoint"
submit_status=$?
set -e

printf 'submission exit status: %d\n' "$submit_status"
exit "$submit_status"
