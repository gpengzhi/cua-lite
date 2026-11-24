# webharbor.v1

`--env-id` `webharbor.v1`

[WebHarbor](https://github.com/aiming-lab/WebHarbor) v1 in CUA-Lite: 153 local mirrors of
real websites (accounts, carts, databases) and 3,518 tasks, each scored by its own
programmatic verifier.

| | |
|---|---|
| Env id | `webharbor.v1` (task keys `webharbor.v1@<site>--<n>`, e.g. `webharbor.v1@amazon--5`) |
| Tasks | 3,518 from HF [`ChilleD/WebHarbor-Tasks`](https://huggingface.co/datasets/ChilleD/WebHarbor-Tasks) @ `3b1da40d` |
| Splits | `train` (2,288 = upstream `webharbor-train`), `eval` (1,230: everything else) |
| Subsets | `others.subsets`: `train`, `test` (306, 2 per site), `webvoyager` (643), `unused` (311); 30 tasks are in both `test` and `webvoyager` |
| Backend | DEDICATED: one site container + one browser sidecar per episode |
| Reward | verifier verdict: 1.0 pass / 0.0 fail; no verdict raises `WebHarborVerifierError` |
| License | upstream declares none (repo and datasets): internal use only, do not redistribute the images |

## How an episode runs

```
host (main.py) ──HTTP :26xxx──▶ site container  wildawm/webharbor:<site>-v1   (upstream image, unmodified)
                                 │  entrypoint: seed DB -> instance/, snapshot /var/lib/webharbor/initial.db,
                                 │  serve the site on its registered port (amazon: 40001)
                                 └─ shares network + PID namespaces with
                                    browser sidecar  cua-lite/webharbor.webvoyager:latest
                                       runtime/browser_server.py on :8000 (bind-mounted), Chromium at
                                       http://localhost:<port>/ exactly as the task instruction says
```

* **Reset**: start the pair (`container.py`), open the task's start URL. The site DB is the
  seed, so tasks that write data never see another episode's changes.
* **Step**: the webharbor.webvoyager Selenium server runs the actions one at a time; after
  each one the sidecar records the page URL, title, visible text and screenshot. Navigation
  can only reach the task's mirror: `goto`/`navigate` elsewhere is a model-visible action
  error, and a Chromium policy blocks every other host and `file://`.
* **End** (`response`, `terminate` or the step budget): the sidecar writes the verifier run
  dir (`runtime/trajectory.py`: WebHarbor's `trajectory.json` schema, `screenshots/`,
  `downloads/` and `browser-state.json`); the host copies it and
  the task's `tests/` into the site container and runs `runtime/grade.py` there. That is
  upstream's `tests/test.sh` minus `build_trajectory.py`: seed and live DBs into the run
  dir, rebuild `verify/`, the `docker` stand-in, run `verify_<n>.py`, parse its verdict.
  Every step also carries `page_text` (the observed text, under the name irs-refund's
  grader reads), the closing `done` step a successful `action_result`, and off-mirror
  pages stay out of the URL evidence. craigslist, phet-simulations and drugs-com need
  their own run-package layout (`env_kwargs.run_package`, see `Recorder` in
  `runtime/trajectory.py`).
* **Close**: remove both containers. The sidecar dies with the site container's PID
  namespace even if the env-server crashes; only the site container is reaper-visible.

## Setup

```bash
# 1. Task catalog: downloads the ~490 MB Harbor snapshot to a temp dir, then writes
#    .cache/tasks.json and one verifier-tests archive per site (.cache/tests/<site>.tar.gz, ~113 MB)
uv run --no-sync bash lite/gym/envs/webharbor/v1/scripts/install.sh tasks

# 2. Browser sidecar image (shared with webharbor.webvoyager)
uv run --no-sync bash lite/gym/envs/webharbor/webvoyager/scripts/install.sh      # or `pull`

# 3. Site images (compressed download): all 153 / the `test` subset 36.8 GB, the 15
#    `webvoyager` sites 6.4 GB; only a 1 GB base layer is shared, a site adds ~0.23 GB (max 1.3)
WEBHARBOR_V1_REGISTRY_MIRROR=<docker-hub-proxy> \
  uv run --no-sync bash lite/gym/envs/webharbor/v1/scripts/install.sh pull --subset test
#    ... or --sites amazon,adopt_a_pet (the catalog's `site` names), or --all (153 images)

# Another host without registry access: save here, load there
uv run --no-sync bash lite/gym/envs/webharbor/v1/scripts/install.sh save /shared/dir --subset test
uv run --no-sync bash lite/gym/envs/webharbor/v1/scripts/install.sh load /shared/dir

uv run --no-sync bash lite/gym/envs/webharbor/v1/scripts/install.sh status
```

A host that shares this checkout (e.g. over a shared disk) reads the same `.cache/`, so
only one host needs Hugging Face access for `tasks`.

## Usage

```bash
uv run python scripts/rollout.py \
  --model-id gpt-5.5 --env-id webharbor.v1 --splits eval --concurrency 32 \
  --filter "lambda m: 'test' in m.others['subsets'] and not m.others['uses_llm_judge']" \
  --config-path scripts/configs/gpt/default/webharbor.v1/default.yaml
```

`devs/exps/eval/webharbor.v1/run.sh <model-id>` wraps this (`EVAL_SUBSET`,
`EVAL_INCLUDE_LLM_JUDGE`). Defaults (`configs/default.yaml`): 50 steps (the upstream
harness budget), 1280×720 viewport, `step_timeout` 420 s because the last step grades.

### Tasks that need an LLM judge

134 verifiers (`others.uses_llm_judge`, mostly cambridge-dictionary, merriam-webster, ign,
kaggle, versus, healthline) call an LLM helper. Without a judge those helpers return a
non-pass instead of failing, so such a task resets with `EnvDepsMissingError` unless the
env-server has one:

```bash
export WEBHARBOR_V1_JUDGE_MODEL=azure_openai/gpt-4.1
export WEBHARBOR_V1_JUDGE_BASE_URL=https://<openai-compatible-endpoint>/v1
export WEBHARBOR_V1_JUDGE_API_KEY_VAR=MY_JUDGE_KEY   # name of the variable holding the key
```

The key reaches only the grader process (`docker exec -e OPENAI_API_KEY`, by name). Or
skip those tasks with `not m.others['uses_llm_judge']`.

The verifiers disagree on the `OPENAI_BASE_URL` convention: versus and merriam-webster
POST to the URL as the complete chat endpoint, while every other judge site appends
`/chat/completions` itself. The env completes the base URL for those two sites
(`judge.full_endpoint_sites` in the config), so a single
`WEBHARBOR_V1_JUDGE_BASE_URL` (the `/v1` base form) serves all of them.

`make_kwargs.step_timeout` (default 420 s) must cover the terminal step's three stages:
the finalize RPC, two `docker cp`s, and the verifier run (`verifier_timeout_s` + 60 s
slack). With the default 240 s verifier budget 420 s is enough — a judge verifier's LLM
calls all run inside that 240 s budget. If you raise `verifier_timeout_s` for judge
runs, raise `step_timeout` to match.

## Differences from upstream Harbor runs (deliberate)

* The agent drives CUA-Lite's browser tools (the webharbor.webvoyager Selenium action set),
  not upstream's OpenWebRL / browser-use / OpenCode harnesses: scores compare within
  CUA-Lite, not with upstream harness numbers.
* The trajectory comes from the sidecar's own per-action capture, not from
  `build_trajectory.py`; it follows the reference `agent_demo/agent.py` schema and
  upstream's normalization (on-origin steps only, closing `done` step with the answer).
* A verifier with no verdict (timeout, crash) raises `WebHarborVerifierError` and the
  sample is dropped; upstream's `test.sh` scores it 0.
* The site runs from the unmodified per-site image — its entrypoint also starts an
  idle in-container Chromium that nothing drives — but the agent's browser lives in a
  sidecar with its own mount namespace, so the agent cannot read the site's files.

## Relationship to webharbor.webvoyager

`webharbor.webvoyager` runs the same 643 WebVoyager questions on the first (May 2026)
15-site release with a screenshot LLM judge, in one shared container. Here the
`webvoyager` subset runs them on the v1 mirrors with WebHarbor's verifiers. The scores
measure different things; keep them apart. The two envs share the browser image and
action server, so `webharbor.webvoyager`'s `docker/` sources gate this env's sidecar too.

## Troubleshooting

* `install.sh tasks` fails with `CERTIFICATE_VERIFY_FAILED` behind a TLS-intercepting
  proxy: `export SSL_CERT_FILE=/etc/ssl/certs/ca-certificates.crt`.
* `site image ... is not in the local docker store`: `install.sh pull --sites <site>`.
* Host ports 26000-26999 are this env's RPC band (one per live episode).
* Containers are named `lite-env-<port>-<session>-webharbor.v1-<task>-<id>` (site) and
  `...-webharbor.v1_browser-...` (sidecar).
