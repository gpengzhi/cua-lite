# WebArena-Verified

`--env-id` `webarena_verified`

[WebArena-Verified](https://github.com/ServiceNow/webarena-verified) (812 tasks, split `eval`) scored by the **official** grader (`webarena-verified eval-tasks`). See [docs/envs.md](/docs/envs.md) for the env contract.

## How it runs

- **Sites**: every episode boots its own container of each site its task writes to
  (shopping, shopping_admin, reddit, gitlab; family `DEDICATED`,
  [`container.py`](/lite/gym/envs/webarena_verified/container.py)) from the official image,
  so it starts from the seed data and its writes reach no other episode. A container is
  ready 5-30 s after `docker run` (gitlab is the slowest) and is removed when the episode
  closes. Readiness only proves the site's ready page: right after boot gitlab can still
  serve `GitLab is not responding (502)` on other paths, so `reset()` retries each start
  URL and the whole gitlab form login while the answer is 5xx, the navigation itself
  fails (connection refused, timeout) or the sign-in POST stays on the form
  (`start_url_5xx_retry_s`, default 90 s); a site still failing after that is a bad
  boot, raised as `CapacityExhausted` so the episode is retried on a fresh one. The
  read-only map and wikipedia sites stay shared, in containers
  `scripts/install.sh` starts on this host (see [Setup](#setup)).
- **Site config**: the WebArena-Verified `config.json` names the sites and their
  credentials. The catalog's prompts and start URLs are rendered with its URLs; each episode
  replaces the writable sites' URLs with its own containers' (`http://localhost:<port>`,
  ports 27000-27999, bound to 127.0.0.1), and the grader reads that rebased config, so the
  writable sites' URLs in `config.json` only name them and need not answer.
- **Browser**: one host Playwright Chromium per episode. The context records the
  `network.har` the grader reads, sends the optimized images' auto-login headers
  (shopping, shopping_admin, reddit), and form-logs-in to GitLab in a separate
  context so login traffic stays out of the HAR. Every task start URL opens as a tab.
- **Task text**: the official per-site prompt from `examples/prompts/<sites>.md`.
- **Answer + score**: the final response JSON `{task_type, status, retrieved_data,
  error_details}` is written to `agent_response.json`; after the context closes,
  `eval-tasks` writes `eval_result.json` and its `score` is the episode reward. A
  grader CLI crash raises (the rollout retries) instead of scoring 0. `status=error`
  in `eval_result.json` is kept as score 0 and logged: the grader also reports it
  when a reply does not fit the task's result schema.

## Observation modes

| `observation_mode` | Model sees | Model acts with | Agents |
|---|---|---|---|
| `dom` | numbered interactive elements + page text + screenshot | element tools `click`/`fill`/`select_option`/`hover` (`target=N`), `scroll`, `wait`, plus `goto`/`back`/`switch_tab` and `response` | [`qwen3_8/default/webarena_verified/dom.yaml`](/scripts/configs/qwen3_8/default/webarena_verified/dom.yaml) |
| `screenshot` (default) | screenshot | `[0,1000]` coordinates + nav/tab tools | [`qwen3_8/default/webarena_verified/default.yaml`](/scripts/configs/qwen3_8/default/webarena_verified/default.yaml) |

`dom` carries the observation and action semantics of our in-house
WebArena-Verified agent script (`llm_agent.py`, not part of the upstream repo; see
`page.py`), except that `switch_tab` changes the observed page. Each observation
starts with `Step i/N` and `Open tabs:`, which marks the active tab. Its tools are env extra tools, so any tool-calling agent family
uses them by listing them in `extra_tools` with `valid_actions: []`; the element
tools share names with GUI actions and are routed by their `target` argument.

The history shape lives in the `webarena_verified.history`
protocol ([`lite/agents/extensions/webarena_verified`](/lite/agents/extensions/webarena_verified/protocol.py)):
every step stays without its reasoning, the newest `keep_full_obs` observations
in full and older ones as their header lines plus that step's error, only the
newest observation's own screenshot,
and an estimated `context_budget_tokens` cap. `dom.yaml` selects it with
`protocol_key`.

In `screenshot` mode `terminate` carries no text, yet every task is scored on the
response JSON, so the first bare `terminate` is answered with a request for the
JSON; a second one ends the episode as `UNKNOWN_ERROR`. An init script also swaps
native `<select>` popups for an in-page list, because headless Chromium draws the
popup but ignores clicks on its options.

## Setup

```bash
# 1. The official grader in a venv of its own (it pins pydantic==2.12.0, this
#    repo locks a newer one), and Playwright Chromium in this repo's venv
uv venv ~/.venvs/webarena-verified
uv pip install --python ~/.venvs/webarena-verified/bin/python webarena-verified
uv pip install playwright && uv run --no-sync python -m playwright install chromium

# 2. A WebArena-Verified config.json (site URLs on this host + credentials, example
#    below), then the task catalog: start URLs + official prompts into .cache/,
#    with the config copied to .cache/site_config.json
uv run python lite/gym/envs/webarena_verified/scripts/build_tasks.py \
  --repo /path/to/webarena-verified --site-config /path/to/config.json \
  --grader-bin ~/.venvs/webarena-verified/bin/webarena-verified

# 3. The site images, and the shared map + wikipedia sites (WAV_DATA: see below)
WAV_DATA=/path/to/wav-data bash lite/gym/envs/webarena_verified/scripts/install.sh

# 4. One episode per site, answered with the grader's expected response
uv run python lite/gym/envs/webarena_verified/scripts/smoke.py
```

Point `server_kwargs.grader_bin` at that venv's `webarena-verified` (the default
looks it up on `PATH`). Chromium also needs its system libraries
(`playwright install-deps chromium`, as root).

`config.json` with the upstream default ports (the shared sites' ports must be free on
this host, and `install.sh` publishes them, the map's env-ctrl on port + 1; the writable
sites' URLs only name them, see [How it runs](#how-it-runs)):

```json
{"environments": {
  "__SHOPPING__": {"urls": ["http://localhost:7770"], "use_header_login": true,
                   "credentials": {"username": "emma.lopez@gmail.com", "password": "Password.123"}},
  "__SHOPPING_ADMIN__": {"urls": ["http://localhost:7780/admin"], "use_header_login": true,
                         "credentials": {"username": "admin", "password": "admin1234"}},
  "__REDDIT__": {"urls": ["http://localhost:9999"], "use_header_login": true,
                 "credentials": {"username": "MarvelsGrantMan136", "password": "test1234"}},
  "__GITLAB__": {"urls": ["http://localhost:8023"],
                 "credentials": {"username": "byteblaze", "password": "hello1234"}},
  "__WIKIPEDIA__": {"urls": ["http://localhost:8888"]},
  "__MAP__": {"urls": ["http://localhost:3000"]}
}}
```

Writable-site origins must carry an explicit port and stay outside 27000-27999 (the
per-episode container band); every origin must be unique. A bad origin is rejected at
reset.
`WEBARENA_VERIFIED_CONFIG` replaces `configs/default.yaml` whole, so an old override
needs the current `server_kwargs.site_boot_timeout_s` / `max_workers` and
`make_kwargs.reset_timeout`.

`install.sh` (no argument: `load`, `volumes`, `up`; see its header for each command)
loads all six images and runs the shared sites as `wav_wikipedia` and `wav_map` on
127.0.0.1, plus what they need beyond `docker run`:

- **Data** in `$WAV_DATA/data/`: `wikipedia_en_all_maxi_2022-05.zim`
  (`http://metis.lti.cs.cmu.edu/webarena-images/`) and the map's `osm_tile_server.tar`,
  `nominatim_volumes.tar`, `osrm_routing.tar`
  (`https://webarena-map-server-data.s3.amazonaws.com/`), about 280 GB in all. Images
  are pulled, or loaded from `$WAV_DATA/docker/<image>.tar` (`/` and `:` as `_`) on
  hosts without Docker Hub.
- **Wikipedia**: `am1n3e/webarena-verified-wikipedia` is arm64-only. It wraps
  kiwix-serve 3.3.0, which serves the same zim here with the same landing page
  (`scripts/wikipedia_index.html`).
- **Map**: its 9 volumes are filled from the tars (about 190 GB), and
  `scripts/fix_map_site.sh` runs after a new container's first start. It fixes a missing
  supervisord socket (env-ctrl `/status` hangs), a tile timeout shorter than a cold
  render (tiles 404), and precompressed assets that still point the geocoder and router
  at `localhost:8080`.

`smoke.py` takes the grader and site config from the env config; with `--server` it
runs through an env-server (same env config as the server, `--out` on the server host).

A writable-site container holds about 0.3 GB (reddit) to 4-6 GB (gitlab) of memory, so
size `--concurrency` to the host as well as to the model server: keep it at or below the
model server's `--max-running-requests`, since excess requests queue past the request
timeout and the episodes fail on the provider, not on the task. Containers are named
`lite-env-<port>-...-webarena_verified-<task>-<site>-<id>`; a task on two writable sites
(23 tasks, e.g. gitlab + reddit) gets one of each.

Upgrading from the shared-site mode: the old `wav_shopping`, `wav_shopping_admin`,
`wav_reddit` and `wav_gitlab` containers are no longer used. Remove them with
`docker rm -f -v` if nothing else uses them; keep `wav_map` and `wav_wikipedia`, which
this env still reads.

## Run

```bash
uv run python scripts/rollout.py \
  --model-id Qwen/Qwen3.8-27B \
  --sglang-server-url http://<host>:8007 \
  --env-id webarena_verified \
  --splits eval \
  --config-path scripts/configs/qwen3_8/default/webarena_verified/dom.yaml \
  --env-kwargs '{"trajectory_dir": "/abs/path/webarena_verified_runs"}' \
  --concurrency 8
```

`scripts/run_eval.sh` wraps this command (`SGLANG_URL`, `THINKING`, `TASK_IDS`,
...; see its header). Add `--agent-kwargs '{"enable_thinking": true}'` for thinking on. Per episode,
`<trajectory_dir>/<task_id>_<uid>/<task_id>/` holds `network.har`,
`agent_response.json`, `final_reply.txt`, `eval_result.json`, and `grader.log`.
`trajectory_dir` is a path on the host that runs the env (the env-server host when
`CUA_LITE_ENV_SERVER_URL` is set). Left empty, each episode writes to a temp dir
that `close()` deletes.

### Scored runs

One concurrent pass over all 812 tasks:
`OUT_DIR=<run> SGLANG_URL=... bash lite/gym/envs/webarena_verified/scripts/run_eval.sh`.
374 of them are MUTATE (`metadata.others["mutating"]`, from the expected `task_type` when
`build_tasks.py` builds the catalog). Each runs on fresh containers of the sites it writes,
so it starts from the seed state the grader expects whatever ran before it, and a retry
reruns it on fresh sites too.

A catalog built before `mutating` existed fails at import; rerun `build_tasks.py`.
