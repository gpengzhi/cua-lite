"""End-to-end check of the webarena_verified stack without a model: one episode per site.

Each episode runs on a task graded on the response alone: reset (Chromium, the auto-login
header or GitLab's form login, the start tabs), one dom step, then the grader's own
expected response as the final answer, so a working stack scores 1.0 through the official
``webarena-verified eval-tasks``. The start page must also show the logged-in state.
Wikipedia has no such task (each is also graded on visited URLs), so its episode switches
to the wikipedia tab, checks that it reached the landing page of ``wikipedia_index.html``,
and is not graded.

Run on the host with the sites and the grader; paths come from the env config
(``WEBARENA_VERIFIED_CONFIG`` or ``configs/default.yaml``):
    uv run python lite/gym/envs/webarena_verified/scripts/smoke.py
Through an env-server, with the same env config as the server (for the grader dataset and
the site credentials) and an --out path on the server host:
    uv run python lite/gym/envs/webarena_verified/scripts/smoke.py \\
        --server http://127.0.0.1:30100 --out /abs/path/on/server
Episode files (network.har, agent_response.json, eval_result.json, grader.log) stay in --out.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ENV_DIR = Path(__file__).resolve().parents[1]
REPO = ENV_DIR.parents[3]
ENV_ID = "webarena_verified"
SITES = ("shopping", "shopping_admin", "reddit", "gitlab", "wikipedia", "map")
WIKIPEDIA_LANDING = re.search(
    r'url=([^"\s>]+)', (ENV_DIR / "scripts" / "wikipedia_index.html").read_text()
).group(1)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--server", default="", help="env-server URL; empty runs the env in-process")
    p.add_argument("--sites", nargs="+", default=list(SITES), choices=SITES)
    p.add_argument("--out", type=Path, help="episode root; required (absolute) with --server "
                   "[.logs/webarena_verified/smoke_<time>]")
    args = p.parse_args()
    if args.server and not (args.out and args.out.is_absolute()):
        p.error("--server needs an absolute --out on the server host")
    args.out = args.out or REPO / ".logs" / ENV_ID / time.strftime("smoke_%Y%m%d_%H%M%S")
    return args


def env_paths() -> tuple[str, Path]:
    """The grader CLI and site config of the env config, resolved as ``main.py`` does.

    Not imported from ``main``: importing it registers the catalog, which a --server
    client need not have.
    """
    from lite.gym.utils import config as env_config

    kwargs = env_config.load(str(ENV_DIR)).server_kwargs
    site_config = kwargs["site_config_file"] or ENV_DIR / ".cache" / "site_config.json"
    return os.path.expanduser(kwargs["grader_bin"]), Path(site_config).expanduser()


def expected_responses(grader_bin: str) -> dict[str, dict]:
    """Expected response of each SUCCESS task graded on the response alone."""
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "dataset.json"
        proc = subprocess.run([grader_bin, "dataset-get", "--output", str(out)],
                              capture_output=True, text=True)
        if proc.returncode != 0:
            sys.exit(f"{grader_bin} dataset-get failed (exit {proc.returncode}): "
                     f"{(proc.stdout + proc.stderr).strip()[-500:]}")
        dataset = json.loads(out.read_text())
    expected = {}
    for task in dataset:
        evals = task["eval"]
        if [e["evaluator"] for e in evals] == ["AgentResponseEvaluator"]:
            if evals[0]["expected"].get("status") == "SUCCESS":
                expected[str(task["task_id"])] = evals[0]["expected"]
    return expected


def site_base_url(site_config: dict, site: str) -> str | None:
    """The site's URL as the env picks it (``main._site_base_url``), or None if absent."""
    env = site_config["environments"].get(f"__{site.upper()}__")
    if not env or not env.get("urls"):
        return None
    return env["urls"][env.get("active_url_idx") or 0].rstrip("/")


def page_checks(site_config: dict) -> dict[str, tuple[str, bool]]:
    """Start-page text showing the logged-in state: (needle, expected present).

    Magento fills its "Welcome, <name>" greeting in later by script; its Sign Out link
    is in the page itself. Reddit shows the configured user, if there is one.
    """
    checks = {
        "shopping": ("Sign Out", True),
        "shopping_admin": ("please sign in", False),
        "gitlab": ("Title: Sign in", False),
    }
    reddit = site_config["environments"].get("__REDDIT__", {})
    if user := (reddit.get("credentials") or {}).get("username"):
        checks["reddit"] = (user, True)
    return checks


def task_sites(gym) -> dict[str, list[str]]:
    return {
        tid: gym.registry.task_metadata(ENV_ID, tid).others["sites"]
        for tid in gym.registry.task_ids(ENV_ID, split="eval")
    }


def pick_task(sites: dict[str, list[str]], site: str, expected: dict[str, dict]) -> str | None:
    """A task on this site, single-site first: graded on the response alone if there is one."""
    tasks = [tid for tid, s in sites.items() if site in s]
    graded = [tid for tid in tasks if tid in expected]
    return min(graded or tasks, key=lambda tid: (len(sites[tid]), int(tid)), default=None)


def tab_index(text: str, base_url: str) -> int:
    """Index of the first tab on ``base_url`` in the observation's ``Open tabs:`` line."""
    line = next((ln for ln in text.splitlines() if ln.startswith("Open tabs:")), None)
    if line is None:
        raise ValueError("no 'Open tabs:' line in the reset observation")
    for index, url in re.findall(r"(\d+)(?: \(active\))?: (\S+?)(?:,|$)", line[len("Open tabs:"):]):
        if url.startswith(base_url):
            return int(index)
    raise ValueError(f"no tab on {base_url}: {line}")


async def episode(gym, task_id: str, expected: dict | None, out: Path, wiki_url: str | None):
    """Reset, one dom step, then the expected answer; returns the step's page text and result."""
    from lite.core.messages.final import make_no_tool_call_final_actions
    from lite.core.tools.calls import make_tool_call

    env = gym.make(
        f"{ENV_ID}@{task_id}",
        observation_mode="dom",
        extra_tools=["switch_tab", "wait", "response"],
        valid_actions=[],
        trajectory_dir=str(out),
        max_steps=5,
        skip_eval=expected is None,
    )
    final = None
    try:
        obs = await env.reset()
        if wiki_url:  # observe the wikipedia tab with its full URL
            call = make_tool_call("switch_tab", {"index": tab_index(obs.text, wiki_url)},
                                  call_id="smoke_step")
        else:  # one step lets the page run its scripts
            call = make_tool_call("wait", call_id="smoke_step")
        page = (await env.step([call])).results[0].text or ""
        if expected is not None:
            answer = {
                "task_type": expected["task_type"].upper(),
                "status": expected["status"],
                "retrieved_data": expected.get("retrieved_data"),
                "error_details": None,
            }
            final = await env.step(make_no_tool_call_final_actions(json.dumps(answer)))
    finally:
        await env.close()
    return page, final


async def main() -> int:
    args = parse_args()
    if args.server:
        os.environ["CUA_LITE_ENV_SERVER_URL"] = args.server
    import lite.gym as gym

    grader_bin, site_config_path = env_paths()
    site_config = json.loads(site_config_path.read_text())
    wiki = site_base_url(site_config, "wikipedia")
    checks = page_checks(site_config)
    expected = expected_responses(grader_bin)
    sites = task_sites(gym)
    if not args.server:
        args.out.mkdir(parents=True, exist_ok=True)
    print(f"mode: {args.server or 'local env'}; episodes in {args.out}")

    failed = 0
    for site in args.sites:
        task_id = pick_task(sites, site, expected)
        if task_id is None or (site == "wikipedia" and not wiki):
            failed += 1
            print(f"FAIL {site:15s} " + ("no __WIKIPEDIA__ URL in the site config" if task_id
                                         else "no task on this site in the catalog"))
            continue
        start = time.monotonic()
        try:
            page, final = await episode(gym, task_id, expected.get(task_id), args.out,
                                        wiki if site == "wikipedia" else None)
        except Exception as e:  # noqa: BLE001 - report every site
            failed += 1
            print(f"FAIL {site:15s} task {task_id}: {type(e).__name__}: {e}")
            continue
        url = next((ln for ln in page.splitlines() if ln.startswith("URL:")), "URL: ?")
        if site == "wikipedia":
            page_ok, check = WIKIPEDIA_LANDING in url, "landing page"
        elif site in checks:
            needle, present = checks[site]
            page_ok, check = (needle in page) == present, "login"
        else:
            page_ok, check = True, ""
        if final is None:
            graded, ok = "not graded", page_ok
        else:
            graded = f"reward {final.reward} ({final.info.get('eval_status')})"
            ok = final.reward == 1.0 and page_ok
        failed += not ok
        note = f"  {check} {'ok' if page_ok else 'NOT SEEN'}" if check else ""
        print(f"{'ok  ' if ok else 'FAIL'} {site:15s} task {task_id}: {graded}, "
              f"{time.monotonic() - start:.0f}s{note}")
        print(f"       {url[:150]}")
    print("all sites ok" if not failed else f"{failed} site(s) failed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
