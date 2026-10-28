#!/usr/bin/env bash
# Example launcher for the Harness-GUI bridge (eval.py + bridge.py).
# Copy it, fill in the <...> placeholders, then run it from anywhere:
#   ./internal/mobile_use/eval_example.sh
#
# <harness-gui>   path to the Harness-GUI checkout, the dir holding agent_loop.py
# <env-server>    a running CUA-Lite env server, e.g. http://127.0.0.1:80
# <model-base>    OpenAI-compatible endpoint the harness model talks to
# <log-root>      where per-task logs and summary.json are written
# --api-key reaches the harness as its model key. dummy is enough for an
# endpoint that does not check auth; otherwise pass a real key, or drop the
# flag to use settings.yaml's.
#
# mobileworld takes two more flags. Its tasks carry no complexity, so add the
# step budget the official gateway uses; and its ask-user tasks need a live
# person answering, which this bridge cannot do, so leave them out:
#   --max-steps 100 \
#   --filter "lambda m: 'agent-user-interaction' not in m.others.get('tags', [])" \
# androidworld and mobilegym need neither: their per-task budget comes from the
# registry (androidworld's complexity, mobilegym's manifest max_steps).

set -euo pipefail
cd "$(dirname "$0")/../.."

exec uv run --no-sync python internal/mobile_use/eval.py \
  --env-id androidworld \
  --splits eval \
  --env-kwargs '{"step_timeout":180}' \
  --concurrency 16 \
  --harness-root "<harness-gui>" \
  --env-server-url "<env-server>" \
  --model-base-url "<model-base>" \
  --api-key dummy \
  --log-root "<log-root>"
