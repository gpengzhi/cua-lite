# WebArena-Verified

`--env-id` `webarena_verified`

[WebArena-Verified](https://github.com/ServiceNow/webarena-verified) (812 tasks, split `eval`) scored by the **official** grader (`webarena-verified eval-tasks`). See [docs/envs.md](/docs/envs.md) for the env contract.

## How it runs

- **Sites** run outside CUA-Lite (family `REMOTE`), in containers that
  `scripts/install.sh` starts on this host (see [Setup](#setup)). The env only needs their
  URLs and credentials from a WebArena-Verified `config.json`.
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

# 3. The sites, on that config's ports (WAV_DATA: see below)
WAV_DATA=/path/to/wav-data bash lite/gym/envs/webarena_verified/scripts/install.sh

# 4. One episode per site, answered with the grader's expected response
uv run python lite/gym/envs/webarena_verified/scripts/smoke.py
```

Point `server_kwargs.grader_bin` at that venv's `webarena-verified` (the default
looks it up on `PATH`). Chromium also needs its system libraries
(`playwright install-deps chromium`, as root).

`config.json` with the upstream default ports (any free ports on this host work;
`install.sh` publishes whatever the config says, env-ctrl on port + 1):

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

`install.sh` (no argument: `load`, `volumes`, `up`; see its header for each command)
runs the official images as `wav_<site>` containers on 127.0.0.1, plus what they need
beyond `docker run`:

- **Data** in `$WAV_DATA/data/`: `wikipedia_en_all_maxi_2022-05.zim`
  (`http://metis.lti.cs.cmu.edu/webarena-images/`) and the map's `osm_tile_server.tar`,
  `nominatim_volumes.tar`, `osrm_routing.tar`
  (`https://webarena-map-server-data.s3.amazonaws.com/`), about 280 GB in all. Images
  are pulled, or loaded from `$WAV_DATA/docker/<image>.tar` (`/` and `:` as `_`) on
  hosts without Docker Hub.
- **Wikipedia**: `am1n3e/webarena-verified-wikipedia` is arm64-only. It wraps
  kiwix-serve 3.3.0, which serves the same zim here with the same landing page
  (`scripts/wikipedia_index.html`).
- **GitLab**: nginx listens on the external URL's port, so that port is published as is.
- **Map**: its 9 volumes are filled from the tars (about 190 GB), and
  `scripts/fix_map_site.sh` runs after a new container's first start. It fixes a missing
  supervisord socket (env-ctrl `/status` hangs), a tile timeout shorter than a cold
  render (tiles 404), and precompressed assets that still point the geocoder and router
  at `localhost:8080`.

`smoke.py` takes the grader and site config from the env config; with `--server` it
runs through an env-server (same env config as the server, `--out` on the server host).

Mutating tasks change site state and env-ctrl `init` only resets base URLs, so
recreate the site containers before each scored pass (`install.sh recreate`:
shopping, shopping_admin, reddit, gitlab); see [Scored runs](#scored-runs). Keep `--concurrency` at or below
the model server's `--max-running-requests`: excess requests queue past the request
timeout and the episodes fail on the provider, not on the task.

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

`scripts/run_eval.sh` wraps this command (`SGLANG_URL`, `THINKING`, `TASK_IDS`, `PASS`,
...; see its header). Add `--agent-kwargs '{"enable_thinking": true}'` for thinking on. Per episode,
`<trajectory_dir>/<task_id>_<uid>/<task_id>/` holds `network.har`,
`agent_response.json`, `final_reply.txt`, `eval_result.json`, and `grader.log`.
`trajectory_dir` is a path on the host that runs the env (the env-server host when
`CUA_LITE_ENV_SERVER_URL` is set). Left empty, each episode writes to a temp dir
that `close()` deletes.

### Scored runs

374 of the 812 tasks are MUTATE (`metadata.others["mutating"]`, from the expected
`task_type` when `build_tasks.py` builds the catalog). They write shared site state, and
one task's leftovers can block or false-satisfy another, so a scored run follows the
read/write split of `browsergym.webarena`:

```bash
bash lite/gym/envs/webarena_verified/scripts/install.sh recreate  # on the sites' host
PASS=read  OUT_DIR=<run> SGLANG_URL=... bash lite/gym/envs/webarena_verified/scripts/run_eval.sh
bash lite/gym/envs/webarena_verified/scripts/install.sh recreate
PASS=write OUT_DIR=<run> SGLANG_URL=... bash lite/gym/envs/webarena_verified/scripts/run_eval.sh
uv run python devs/exps/eval/utils/update_summery.py <run>/rollout
```

- `read`: the 438 RETRIEVE and NAVIGATE tasks, concurrent, on clean sites.
- `write`: the 374 MUTATE tasks one at a time (`CONCURRENCY=1`) in task-id order. That is
  BrowserGym's curated `depends_on` order for this benchmark (its
  `webarena_verified.csv`: every parent has a lower task id). It takes much longer than a
  concurrent pass. One reset does not make the tasks independent: the grader only sees the
  current episode's requests, so a task can fail because an earlier one succeeded. Those
  tasks are 524-527 (after 523, stars), 535-537 (after 533-536, follows), 492, 496, 497 and
  500 (after 470-473, cancelled orders), 774 (after 773, deleted reviews) and 736 (after
  414, LICENSE). When comparing models, report the score with and without these 13.
- Both passes write the same `OUT_DIR`, and `rollout.py` skips completed tasks. The second
  pass overwrites `<run>/rollout/summary.json` with its own tasks only, so the last command
  rebuilds it over both passes; check that it prints `finished=812/812`.

A catalog built before `mutating` existed fails at import; rerun `build_tasks.py`.
