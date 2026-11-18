"""WebHarbor v1 task catalog: Harbor task directories -> ``.cache/tasks.json`` + tests archives.

The published tasks (HF ``ChilleD/WebHarbor-Tasks``) are Harbor task directories
``tasks/<task_id>/{task.toml, instruction.md, tests/}`` plus a ``registry.json``
that is the only place the splits are defined. This module is the ingestion
boundary: it validates each task once, writes one flat catalog row per task
(``main.py`` registers them without re-reading TOML), and packs each site's
verifier ``tests/`` into ``.cache/tests/<site>.tar.gz`` for grading.

Run (``scripts/install.sh tasks`` calls this on a temporary download)::

    python -m lite.gym.envs.webharbor.v1.catalog --tasks-root <snapshot> \\
        --out lite/gym/envs/webharbor/v1/.cache/tasks.json \\
        --tests-out lite/gym/envs/webharbor/v1/.cache/tests
"""

from __future__ import annotations

import argparse
import ast
import io
import json
import re
import tarfile
import tomllib
import warnings
from pathlib import Path
from typing import Any

from lite.gym.envs.webharbor.v1.runtime.trajectory import on_origin

#: The registry entry holding every task; it carries no split meaning.
_ALL_TASKS_DATASET = "webharbor"
#: Upstream dataset names are ``webharbor-<subset>``.
_SUBSET_PREFIX = "webharbor-"
#: The only subset whose tasks are training tasks; every other task is eval.
_TRAIN_SUBSET = "train"

_REQUIRED_ENV_KEYS = (
    "WH_SITE",
    "WH_PORT",
    "WH_DB_NAME",
    "WH_TASK_ID",
    "WH_TASK_QUES",
    "WH_START_URL",
    "WH_VERIFY_MODULE",
)

#: The task's own trajectory builder, inside its tests tar.
_BUILDER = "tests/build_trajectory.py"

#: Functions whose ``llm_*`` calls never decide a verdict: the LLM helpers
#: themselves, and ``advisory_*`` helpers (upstream: "Never load-bearing" -- they
#: only add an [INFO] note, and skip when no judge is configured).
_EXEMPT_FUNCTION_PREFIXES = ("llm_", "advisory_")
#: Local imports a verifier uses: ``import m``, ``from m import``, ``__import__('m')``.
_LOCAL_IMPORT = re.compile(
    r"^\s*(?:from\s+([A-Za-z_]\w*)\s+import|import\s+([A-Za-z_]\w*))|__import__\(\s*['\"]([A-Za-z_]\w*)['\"]",
    re.M,
)


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument(
        "--tasks-root",
        type=Path,
        required=True,
        help="Downloaded ChilleD/WebHarbor-Tasks snapshot (has registry.json).",
    )
    ap.add_argument("--out", type=Path, required=True, help="Catalog JSON to write.")
    ap.add_argument(
        "--tests-out", type=Path, required=True, help="Directory for the per-site tests archives."
    )
    return ap.parse_args(argv)


def _has_judging_llm_call(node: ast.AST, exempt: bool = False) -> bool:
    """An ``llm_*`` call outside the exempt helpers, anywhere under ``node``."""
    for child in ast.iter_child_nodes(node):
        child_exempt = exempt or (
            isinstance(child, ast.FunctionDef | ast.AsyncFunctionDef)
            and child.name.startswith(_EXEMPT_FUNCTION_PREFIXES)
        )
        if not child_exempt and isinstance(child, ast.Call):
            func = child.func
            name = (
                func.id
                if isinstance(func, ast.Name)
                else func.attr
                if isinstance(func, ast.Attribute)
                else ""
            )
            if name.startswith("llm_"):
                return True
        if _has_judging_llm_call(child, child_exempt):
            return True
    return False


def uses_llm_judge(tests_dir: Path, verify_module: str) -> bool:
    """Whether the task's verdict can depend on an LLM judge: a judging ``llm_*``
    call in its verifier module or in a local module it imports, transitively.
    Without a judge those checks fail silently (the helpers return a non-PASS
    instead of raising), so these tasks need one to be scored at all."""
    pending = [verify_module]
    seen: set[str] = set()
    while pending:
        name = pending.pop()
        if name in seen or not (tests_dir / f"{name}.py").is_file():
            continue
        seen.add(name)
        src = (tests_dir / f"{name}.py").read_text(encoding="utf-8", errors="replace")
        with warnings.catch_warnings():  # upstream verifier sources may carry invalid escapes
            warnings.simplefilter("ignore", SyntaxWarning)
            tree = ast.parse(src)
        if _has_judging_llm_call(tree):
            return True
        pending.extend(next(g for g in m.groups() if g) for m in _LOCAL_IMPORT.finditer(src))
    return False


def task_typing_action(tests_tar: bytes) -> str:
    """The trajectory action name a task's own ``build_trajectory.py`` gives typed
    text, read from the task's tests tar (:func:`task_tests_tar`): the ``typed``
    verb of its browser-use map (``GUI_VERB_MAP``), the path a GUI harness's
    capture takes. It is ``type`` on most sites and ``input`` on some, and the
    task's verifier finds typed text under that name only."""
    with tarfile.open(fileobj=io.BytesIO(tests_tar)) as tar:
        builder = tar.extractfile(_BUILDER) if _BUILDER in tar.getnames() else None
        tree = ast.parse(builder.read() if builder is not None else b"")
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id == "GUI_VERB_MAP" for target in node.targets
        ):
            typed = ast.literal_eval(node.value).get("typed")
            if isinstance(typed, str) and typed:
                return typed
    raise ValueError(f"{_BUILDER} maps no GUI_VERB_MAP['typed']")


def task_subsets(registry: list[dict[str, Any]]) -> dict[str, list[str]]:
    """``{task_id: sorted subset names}`` from ``registry.json``.

    Subsets overlap upstream (30 WebVoyager tasks are also test tasks), so a
    task keeps every subset it belongs to. The all-tasks entry is not a subset.
    """
    subsets: dict[str, set[str]] = {}
    for dataset in registry:
        name = str(dataset["name"])
        if name == _ALL_TASKS_DATASET:
            continue
        if not name.startswith(_SUBSET_PREFIX):
            raise ValueError(f"registry.json: unexpected dataset name {name!r}")
        subset = name.removeprefix(_SUBSET_PREFIX)
        for task in dataset["tasks"]:
            subsets.setdefault(str(task["name"]), set()).add(subset)
    return {task_id: sorted(names) for task_id, names in subsets.items()}


def catalog_row(task_dir: Path, subsets: list[str]) -> dict[str, Any]:
    """One validated catalog row for a Harbor task directory."""
    meta = tomllib.loads((task_dir / "task.toml").read_text(encoding="utf-8"))
    environment = meta.get("environment")
    if not isinstance(environment, dict) or not isinstance(environment.get("env"), dict):
        raise ValueError(f"{task_dir.name}: task.toml lacks the [environment.env] table")
    env = environment["env"]
    docker_image = environment.get("docker_image")
    if not docker_image:
        raise ValueError(f"{task_dir.name}: task.toml lacks environment.docker_image")
    missing = [key for key in _REQUIRED_ENV_KEYS if not env.get(key)]
    if missing:
        raise ValueError(f"{task_dir.name}: task.toml [environment.env] lacks {missing}")
    if not (task_dir / "tests" / f"{env['WH_VERIFY_MODULE']}.py").is_file():
        raise ValueError(f"{task_dir.name}: tests/{env['WH_VERIFY_MODULE']}.py is missing")
    start_url = env["WH_START_URL"]
    if not on_origin(start_url, int(env["WH_PORT"])):
        # The browser sidecar rejects any other origin at reset (the same
        # on_origin): such a task could never produce an episode.
        raise ValueError(
            f"{task_dir.name}: WH_START_URL {start_url!r} is not on the task's own "
            f"mirror (http://localhost:{env['WH_PORT']}/)"
        )
    return {
        "instruction": (task_dir / "instruction.md").read_text(encoding="utf-8").strip(),
        "site": env["WH_SITE"],
        "port": int(env["WH_PORT"]),
        "db_name": env["WH_DB_NAME"],
        "start_url": start_url,
        "verify_module": env["WH_VERIFY_MODULE"],
        "uses_llm_judge": uses_llm_judge(task_dir / "tests", env["WH_VERIFY_MODULE"]),
        "upstream_task_id": env["WH_TASK_ID"],
        "task_ques": env["WH_TASK_QUES"],
        "upstream_url": meta.get("metadata", {}).get("upstream_url", ""),
        "webharbor_revision": meta.get("metadata", {}).get("webharbor_revision", ""),
        "site_image": docker_image,
        "split": "train" if _TRAIN_SUBSET in subsets else "eval",
        "subsets": subsets,
    }


def build_catalog(tasks_root: Path) -> dict[str, dict[str, Any]]:
    """Catalog rows for every task listed in ``registry.json``, keyed by task id."""
    registry = json.loads((tasks_root / "registry.json").read_text(encoding="utf-8"))
    subsets = task_subsets(registry)
    all_tasks = next(d for d in registry if d["name"] == _ALL_TASKS_DATASET)["tasks"]
    catalog: dict[str, dict[str, Any]] = {}
    for task in all_tasks:
        task_id = str(task["name"])
        catalog[task_id] = catalog_row(tasks_root / task["path"], subsets.get(task_id, []))
    return catalog


def pack_tests(tasks_root: Path, catalog: dict[str, dict[str, Any]], out_dir: Path) -> None:
    """One ``<site>.tar.gz`` per site holding ``<task_id>/tests/**`` of its tasks.

    The snapshot has ~40k small files; kept as-is under ``lite/`` it slows every
    scan of the tree, so the env keeps only these archives."""
    out_dir.mkdir(parents=True, exist_ok=True)
    by_site: dict[str, list[str]] = {}
    for task_id, row in catalog.items():
        by_site.setdefault(row["site"], []).append(task_id)
    for site, task_ids in by_site.items():
        with tarfile.open(out_dir / f"{site}.tar.gz", "w:gz") as tar:
            for task_id in sorted(task_ids):
                tar.add(tasks_root / "tasks" / task_id / "tests", arcname=f"{task_id}/tests")


def task_tests_tar(archive: Path, task_id: str) -> bytes:
    """An uncompressed tar of one task's tests rooted at ``tests/``, ready for
    ``docker cp - <container>:/`` (lands at ``/tests``)."""
    prefix = f"{task_id}/tests"
    buf = io.BytesIO()
    found = 0
    with tarfile.open(archive, "r:gz") as src, tarfile.open(fileobj=buf, mode="w") as dst:
        for member in src:
            if member.name != prefix and not member.name.startswith(prefix + "/"):
                continue
            data = src.extractfile(member) if member.isfile() else None
            member.name = "tests" + member.name[len(prefix) :]
            dst.addfile(member, data)
            found += 1
    if not found:
        raise ValueError(f"{archive} holds no tests for {task_id}")
    return buf.getvalue()


def main(argv: list[str] | None = None) -> None:
    args = _parse_args(argv)
    catalog = build_catalog(args.tasks_root)
    pack_tests(args.tasks_root, catalog, args.tests_out)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(catalog, ensure_ascii=False, indent=1), encoding="utf-8")
    counts: dict[str, int] = {}
    for row in catalog.values():
        counts[row["split"]] = counts.get(row["split"], 0) + 1
    judged = sum(row["uses_llm_judge"] for row in catalog.values())
    print(f"wrote {len(catalog)} tasks to {args.out} ({counts}; {judged} need an LLM judge)")


if __name__ == "__main__":
    main()
