#!/usr/bin/env bash
set -euo pipefail

project_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
train_script="$project_dir/scripts/train_diffusion_yhbatch.sh"
invocation_dir="$(pwd -P)"
outputs_dir="$project_dir/outputs"

if [[ -z "${UVDOWNSCALER_DATA_ROOT:-}" && -f "$project_dir/.env" ]]; then
  set -a
  # .env is shell code; only source a file under the user's control.
  source "$project_dir/.env"
  set +a
fi
if [[ -z "${UVDOWNSCALER_DATA_ROOT:-}" ]]; then
  printf '%s\n' 'error: UVDOWNSCALER_DATA_ROOT is missing; copy .env.example to .env and set the data directory' >&2
  exit 2
fi
if [[ ! -d "$UVDOWNSCALER_DATA_ROOT" ]]; then
  printf 'error: UVDOWNSCALER_DATA_ROOT is not a directory: %s\n' "$UVDOWNSCALER_DATA_ROOT" >&2
  exit 2
fi
UVDOWNSCALER_DATA_ROOT="$(cd "$UVDOWNSCALER_DATA_ROOT" && pwd -P)"

checkpoint=''
forward=()
while (( $# > 0 )); do
  case "$1" in
    --checkpoint)
      (( $# >= 2 )) || { printf '%s\n' 'error: --checkpoint requires a path' >&2; exit 2; }
      checkpoint="$2"; shift 2;;
    --checkpoint=*) checkpoint="${1#--checkpoint=}"; shift;;
    --set)
      (( $# >= 2 )) || { printf '%s\n' 'error: --set requires key=value' >&2; exit 2; }
      setting_key="${2%%=*}"
      if [[ "$setting_key" == training.resume ]]; then
        printf '%s\n' 'error: training.resume must be specified with --resume' >&2
        exit 2
      fi
      case "$setting_key" in
        training.log_dir|training.checkpoint_dir|training.deterministic_checkpoint|training.diffusion_checkpoint)
          printf 'error: %s is managed by the submission wrapper\n' "$setting_key" >&2
          exit 2;;
      esac
      forward+=("$1" "$2"); shift 2;;
    --set=*)
      setting="${1#--set=}"
      setting_key="${setting%%=*}"
      if [[ "$setting_key" == training.resume ]]; then
        printf '%s\n' 'error: training.resume must be specified with --resume' >&2
        exit 2
      fi
      case "$setting_key" in
        training.log_dir|training.checkpoint_dir|training.deterministic_checkpoint|training.diffusion_checkpoint)
          printf 'error: %s is managed by the submission wrapper\n' "$setting_key" >&2
          exit 2;;
      esac
      forward+=("$1"); shift;;
    --config)
      (( $# >= 2 )) || { printf '%s\n' 'error: --config requires a path' >&2; exit 2; }
      forward+=("$1" "$2"); shift 2;;
    --config=*) forward+=("$1"); shift;;
    --resume)
      (( $# >= 2 )) || { printf '%s\n' 'error: --resume requires a path' >&2; exit 2; }
      forward+=("$1" "$2"); shift 2;;
    --resume=*) forward+=("$1"); shift;;
    --) printf '%s\n' 'error: -- is not supported by the submission wrapper' >&2; exit 2;;
    *) printf 'error: unsupported diffusion submission option: %s\n' "$1" >&2; exit 2;;
  esac
done

if [[ -z "$checkpoint" ]]; then
  printf '%s\n' 'error: --checkpoint is required' >&2
  exit 2
fi
if [[ ! -f "$checkpoint" ]]; then
  printf 'error: deterministic checkpoint is not a file: %s\n' "$checkpoint" >&2
  exit 2
fi
checkpoint="$(cd "$(dirname "$checkpoint")" && pwd -P)/$(basename "$checkpoint")"

# Relative config and resume paths retain the caller's working-directory semantics.
for ((index = 0; index < ${#forward[@]}; index++)); do
  if [[ "${forward[index]}" == "--config" || "${forward[index]}" == "--resume" ]]; then
    ((index + 1 < ${#forward[@]})) || {
      printf 'error: %s requires a path\n' "${forward[index]}" >&2
      exit 2
    }
    value="${forward[index + 1]}"
    [[ "$value" = /* ]] || value="$invocation_dir/$value"
    forward[index + 1]="$value"
  elif [[ "${forward[index]}" == --config=* ]]; then
    value="${forward[index]#--config=}"
    [[ "$value" = /* ]] || value="$invocation_dir/$value"
    forward[index]="--config=$value"
  elif [[ "${forward[index]}" == --resume=* ]]; then
    value="${forward[index]#--resume=}"
    [[ "$value" = /* ]] || value="$invocation_dir/$value"
    forward[index]="--resume=$value"
  fi
done

mkdir -p "$outputs_dir"
outputs_dir="$(cd "$outputs_dir" && pwd -P)"
timestamp="$(date +%Y%m%d-%H%M%S)"
run_dir=''
for suffix in '' {1..99}; do
  candidate="$outputs_dir/diffusion-$timestamp${suffix:+-$suffix}"
  if mkdir "$candidate" 2>/dev/null; then run_dir="$candidate"; break; fi
done
if [[ -z "$run_dir" ]]; then
  printf 'error: could not create a unique run directory under %s\n' "$outputs_dir" >&2
  exit 1
fi

log_dir="$run_dir/logs"
checkpoint_dir="$run_dir/checkpoints"
diffusion_checkpoint="$checkpoint_dir/diffusion.ckpt"
mkdir -p "$log_dir" "$checkpoint_dir"
export UVDOWNSCALER_DATA_ROOT

printf 'run directory: %s\n' "$run_dir"
printf 'data root: %s\n' "$UVDOWNSCALER_DATA_ROOT"
printf 'deterministic checkpoint: %s\n' "$checkpoint"
printf 'submitting: %s\n' "$train_script"
set +e
yhbatch -p a800x_595 -G 1 -o "$log_dir/yhbatch.log" "$train_script" "${forward[@]}" --set "training.log_dir=$log_dir" --set "training.checkpoint_dir=$checkpoint_dir" --set "training.deterministic_checkpoint=$checkpoint" --set "training.diffusion_checkpoint=$diffusion_checkpoint"
submit_status=$?
set -e
printf 'diffusion checkpoint: %s\n' "$diffusion_checkpoint"
printf 'submission exit status: %d\n' "$submit_status"
exit "$submit_status"
