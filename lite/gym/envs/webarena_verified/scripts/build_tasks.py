"""Build the webarena_verified task catalog from a WebArena-Verified checkout.

Usage:
    uv run python lite/gym/envs/webarena_verified/scripts/build_tasks.py \
        --repo /path/to/webarena-verified \
        --site-config /path/to/config.json \
        [--grader-bin /path/to/.venv/bin/webarena-verified]

Writes ``<env>/.cache/tasks.json`` (one row per task: id, sites, intent, rendered
start URLs, the official per-site task prompt, and ``mutating``: the task's
expected ``task_type`` is MUTATE) and copies the site config to
``<env>/.cache/site_config.json``. The env reads only these two files at import,
so registration stays offline.

The task prompt is the repo's own ``examples/prompts/<sites>.md`` rendered with
``INTENT`` / ``START_URLS`` -- the same text the reference agents send.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import tempfile
from pathlib import Path

import jinja2

ENV_DIR = Path(__file__).resolve().parents[1]
CACHE_DIR = ENV_DIR / ".cache"


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--repo", required=True, type=Path, help="WebArena-Verified git checkout")
    p.add_argument(
        "--site-config",
        required=True,
        type=Path,
        help="WebArena-Verified config.json (site URLs + credentials)",
    )
    p.add_argument(
        "--grader-bin",
        default="webarena-verified",
        help="webarena-verified CLI used to render start URLs",
    )
    return p.parse_args()


def _prompt_file(prompts_dir: Path, sites: list[str]) -> Path:
    # Same rule as examples/agents/utils.select_prompt_template.
    path = prompts_dir / ("-".join(sorted(sites, key=str.lower)) + ".md")
    if not path.exists():
        raise FileNotFoundError(f"no official prompt template for sites {sites}: {path}")
    return path


def _agent_inputs(grader_bin: str, site_config: Path, *filters: str) -> list[dict]:
    with tempfile.TemporaryDirectory() as tmp:
        exported = Path(tmp) / "tasks.json"
        subprocess.run(
            [
                grader_bin,
                "agent-input-get",
                "--config",
                str(site_config),
                "--output",
                str(exported),
                *filters,
            ],
            check=True,
        )
        return json.loads(exported.read_text())


def main() -> None:
    args = _parse_args()
    prompts_dir = args.repo / "examples" / "prompts"
    rows = _agent_inputs(args.grader_bin, args.site_config)
    mutating = {
        row["task_id"]
        for row in _agent_inputs(args.grader_bin, args.site_config, "--task-type", "mutate")
    }

    env = jinja2.Environment(undefined=jinja2.StrictUndefined, keep_trailing_newline=True)
    tasks = []
    for row in rows:
        template = env.from_string(_prompt_file(prompts_dir, row["sites"]).read_text())
        tasks.append(
            {
                "task_id": row["task_id"],
                "intent_template_id": row["intent_template_id"],
                "sites": row["sites"],
                "intent": row["intent"],
                "start_urls": row["start_urls"],
                "instruction": template.render(INTENT=row["intent"], START_URLS=row["start_urls"]),
                "mutating": row["task_id"] in mutating,
            }
        )

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    (CACHE_DIR / "tasks.json").write_text(json.dumps(tasks, indent=1, ensure_ascii=False))
    shutil.copyfile(args.site_config, CACHE_DIR / "site_config.json")
    print(f"wrote {len(tasks)} tasks to {CACHE_DIR / 'tasks.json'}")


if __name__ == "__main__":
    main()
