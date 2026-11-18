#!/usr/bin/env bash
# webharbor.v1 browser-container entrypoint, bind-mounted at /opt/cua-v1 by
# lite/gym/envs/webharbor/v1/container.py, which also sets WH_PORT (the site),
# WH_RPC_PORT (this server) and WH_RUN_DIR (the run package). The image is
# cua-lite/webharbor.webvoyager; its Selenium server module (/usr/local/bin/server.py)
# is used as a library by browser_server.py, so its WebSyn control-plane check is
# off (no :8101 here: the site runs in the paired site container, reached at
# localhost:$WH_PORT).
set -euo pipefail

export WEBHARBOR_WEBVOYAGER_REQUIRE_WEBSYN=0
export WEBHARBOR_WEBVOYAGER_MAX_INSTANCES=1
export PYTHONDONTWRITEBYTECODE=1

exec uvicorn browser_server:app --app-dir /opt/cua-v1 --host 0.0.0.0 --port "$WH_RPC_PORT"
