#!/usr/bin/env bash
# WebArena-Verified eval launcher: one rollout of a running model server on the
# dom surface (scripts/configs/qwen3_8/default/webarena_verified/dom.yaml).
#
# Prereqs (see lite/gym/envs/webarena_verified/README.md):
#   - the sites are up and the catalog is built with scripts/build_tasks.py;
#   - the official grader `webarena-verified` is on PATH or set as server_kwargs.grader_bin.
#
# Usage (from the repo root):
#   SGLANG_URL=http://<host>:8007 bash lite/gym/envs/webarena_verified/scripts/run_eval.sh
#   # 6-task smoke, thinking on:
#   SGLANG_URL=http://<host>:8007 THINKING=1 TASK_IDS=0,16,174,178,431,595 \
#     bash lite/gym/envs/webarena_verified/scripts/run_eval.sh
#   # Scored run, on freshly recreated sites (install.sh recreate) before each pass:
#   PASS=read  OUT_DIR=<run> ... run_eval.sh    # RETRIEVE + NAVIGATE, concurrent
#   PASS=write OUT_DIR=<run> ... run_eval.sh    # MUTATE, serial in task-id order
#
# Env vars:
#   SGLANG_URL   (required) model server base URL, without /v1
#   MODEL_ID     model id                         [Qwen/Qwen3.8-27B]
#   THINKING     1 = enable_thinking               [0]
#   TASK_IDS     comma-separated task ids; empty = all 812 tasks
#   PASS         all | read (non-mutating tasks) | write (mutating tasks, forces
#                CONCURRENCY=1 so they run one at a time in task-id order, and
#                --max-attempts 1: a retry would run out of order on sites the
#                earlier attempt already changed)  [all]
#   CONCURRENCY  episodes in flight; keep <= the server's --max-running-requests [8]
#   CONFIG       rollout config                    [.../webarena_verified/dom.yaml]
#   OUT_DIR      rollout logs                      [.logs/webarena_verified/<run>]
#   TRAJECTORY_DIR  per-episode HAR / grader output [$OUT_DIR/env]; the env writes it,
#                so with CUA_LITE_ENV_SERVER_URL set it is required: an absolute (or ~/)
#                path on that host
#   PYTHON       interpreter command               [uv run python]
# Extra arguments are passed through to scripts/rollout.py.
set -euo pipefail

: "${SGLANG_URL:?set SGLANG_URL, e.g. http://localhost:8007}"
MODEL_ID="${MODEL_ID:-Qwen/Qwen3.8-27B}"
THINKING="${THINKING:-0}"
TASK_IDS="${TASK_IDS:-}"
PASS="${PASS:-all}"
CONCURRENCY="${CONCURRENCY:-8}"
attempts=()
case "$PASS" in
  all) ;;
  read) task_filter="not m.others['mutating']" ;;
  write) task_filter="m.others['mutating']"; CONCURRENCY=1; attempts=(--max-attempts 1) ;;
  *) echo "PASS must be all, read or write, got: $PASS" >&2; exit 2 ;;
esac
CONFIG="${CONFIG:-scripts/configs/qwen3_8/default/webarena_verified/dom.yaml}"
read -ra PYTHON_CMD <<< "${PYTHON:-uv run python}"

if [[ "$THINKING" == 1 ]]; then mode=think; thinking_json=true; else mode=nothink; thinking_json=false; fi
OUT_DIR="${OUT_DIR:-.logs/webarena_verified/${MODEL_ID//\//_}_${mode}_$(date +%Y%m%d_%H%M%S)}"
if [[ -n "${CUA_LITE_ENV_SERVER_URL:-}" ]]; then
  # The env-server writes it, and this machine's paths need not exist there.
  : "${TRAJECTORY_DIR:?set TRAJECTORY_DIR to a directory on the env-server host}"
  # shellcheck disable=SC2088  # a literal ~/ prefix: the env expands it on the server
  if [[ "$TRAJECTORY_DIR" != /* && "$TRAJECTORY_DIR" != "~/"* ]]; then
    echo "TRAJECTORY_DIR must be absolute (or ~/...) on the env-server host" >&2
    exit 2
  fi
fi
TRAJECTORY_DIR="${TRAJECTORY_DIR:-$(realpath -m "$OUT_DIR")/env}"

args=(
  --model-id "$MODEL_ID"
  --sglang-server-url "$SGLANG_URL"
  --env-id webarena_verified
  --splits eval
  --config-path "$CONFIG"
  --agent-kwargs "{\"enable_thinking\": $thinking_json}"
  --env-kwargs "{\"trajectory_dir\": \"$TRAJECTORY_DIR\"}"
  --log-root "$OUT_DIR/rollout"
  --concurrency "$CONCURRENCY"
  "${attempts[@]}"
)
if [[ -n "$TASK_IDS" ]]; then
  task_filter="${task_filter:+($task_filter) and }str(m.others['task_id']) in '$TASK_IDS'.split(',')"
fi
if [[ -n "${task_filter:-}" ]]; then
  args+=(--filter "lambda m: $task_filter")
fi

echo "webarena_verified: model=$MODEL_ID thinking=$THINKING pass=$PASS tasks=${TASK_IDS:-all} concurrency=$CONCURRENCY -> $OUT_DIR"
mkdir -p "$OUT_DIR"
exec "${PYTHON_CMD[@]}" scripts/rollout.py "${args[@]}" "$@"
