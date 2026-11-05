#!/usr/bin/env python3
"""Run the MiCUA hybrid code-action agent through a CUA-Lite env server."""

from __future__ import annotations

import argparse
import ast
import asyncio
import copy
import json
import logging
import os
import random
import re
import shutil
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
log = logging.getLogger(__name__)


def _safe(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", value).strip("._") or "run"


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--env-id", default="lite.osworld")
    parser.add_argument("--task-id", default=None)
    parser.add_argument("--config-path", type=Path, default=None)
    parser.add_argument("--splits", nargs="*", default=None)
    parser.add_argument("--head", type=int, default=None)
    parser.add_argument("--sample", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--filter", dest="filter_expr", default=None)
    parser.add_argument("--model-id", default="tongyi/qwen3.5-35b-a3b")
    parser.add_argument("--max-attempts", type=int, default=3)
    parser.add_argument("--max-steps", type=int, default=150)
    parser.add_argument("--concurrency", type=int, default=16)
    parser.add_argument("--max-tokens", type=int, default=32768)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--enable-thinking", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--history-n", type=int, default=100)
    parser.add_argument("--request-timeout", type=float, default=500.0)
    parser.add_argument("--login-password", default="osworld-public-evaluation")
    parser.add_argument(
        "--model-summary",
        action=argparse.BooleanOptionalAction,
        default=False,
    )
    parser.add_argument(
        "--env-kwargs",
        type=json.loads,
        default={},
        help="JSON kwargs forwarded to gym.make(), e.g. '{\"step_timeout\": 180}'.",
    )
    parser.add_argument(
        "--computer-use-root",
        type=Path,
        default=(
            Path(os.environ["COMPUTER_USE_ROOT"]) if os.environ.get("COMPUTER_USE_ROOT") else None
        ),
        help="Source tree containing mi_cua/agents/micua (or set COMPUTER_USE_ROOT).",
    )
    parser.add_argument(
        "--env-server-url",
        default=os.environ.get("CUA_LITE_ENV_SERVER_URL"),
    )
    parser.add_argument(
        "--model-base-url",
        default=os.environ.get("OPENAI_BASE_URL"),
    )
    parser.add_argument(
        "--api-key",
        default=os.environ.get("OPENAI_API_KEY", "dummy"),
    )
    parser.add_argument(
        "--log-root",
        type=Path,
        default=REPO_ROOT / ".log" / "rollout" / "computer_use_eval",
    )
    args = parser.parse_args()
    missing = [
        name
        for name, value in (
            ("--computer-use-root", args.computer_use_root),
            ("--env-server-url", args.env_server_url),
            ("--model-base-url", args.model_base_url),
        )
        if not value
    ]
    if missing:
        parser.error(
            ", ".join(missing)
            + " is required (pass it explicitly or set its documented environment variable)"
        )
    return args


def _merge_run_config(args: argparse.Namespace) -> None:
    from lite.utils.config import deep_merge, load_config

    config = load_config(args.config_path.expanduser()) if args.config_path else {}
    if not isinstance(config, dict):
        raise ValueError(f"Config must contain a mapping: {args.config_path}")
    env_kwargs = config.get("env_kwargs") or {}
    if not isinstance(env_kwargs, dict):
        raise ValueError("config env_kwargs must be a mapping")
    args.env_kwargs = deep_merge(env_kwargs, args.env_kwargs)


def _load_computer_use(root: Path):
    root = root.expanduser().resolve()
    entrypoint = root / "mi_cua" / "agents" / "micua" / "__init__.py"
    if not entrypoint.is_file():
        raise FileNotFoundError(f"MiCUA agent not found: {entrypoint}")
    sys.path.insert(0, str(root))
    from mi_cua.agents.micua import MiCUAHybrid
    from mi_cua.agents.micua.executor import StepExecutor

    return MiCUAHybrid, StepExecutor


def _task_current_date(root: Path, task_id: str) -> str | None:
    """Read the OSWorld-V2 task date without importing benchmark task code."""
    task_path = root / "evaluation_examples" / "task_class" / f"task_{task_id}.py"
    if not task_path.is_file():
        return None
    tree = ast.parse(task_path.read_text(encoding="utf-8"), filename=str(task_path))
    for node in ast.walk(tree):
        if not isinstance(node, (ast.ClassDef, ast.Module)):
            continue
        for statement in node.body:
            if not isinstance(statement, (ast.Assign, ast.AnnAssign)):
                continue
            targets = (
                statement.targets if isinstance(statement, ast.Assign) else [statement.target]
            )
            if not any(
                isinstance(target, ast.Name) and target.id == "task_current_date"
                for target in targets
            ):
                continue
            value = ast.literal_eval(statement.value)
            return value if isinstance(value, str) else None
    return None


def _select_tasks(gym: Any, args: argparse.Namespace) -> list[tuple[str, str]]:
    if args.task_id is not None:
        if args.filter_expr is not None or args.splits is not None:
            raise ValueError("--task-id pins one task; --filter/--splits don't apply")
        catalog = gym.registry.task_ids(args.env_id)
        split = next(
            (name for name, task_ids in catalog.items() if args.task_id in task_ids),
            "task",
        )
        return [(args.task_id, split)]

    from lite.core.utils.filters import parse_filter
    from lite.infer.rollout import collect_tasks

    keep = parse_filter(args.filter_expr) if args.filter_expr else None
    catalog, task_ids = collect_tasks(
        args.env_id,
        splits=args.splits,
        head=args.head,
        sample=args.sample,
        filter_fn=keep,
        rng=random.Random(args.seed),
    )
    split_of = {task_id: split for split, ids in catalog.items() for task_id in ids}
    return [(task_id, split_of.get(task_id, "")) for task_id in task_ids]


def _task_dir(root: Path, task_id: str, split: str) -> Path:
    return (root / _safe(split) if split else root) / _safe(task_id)


def _load_summary(root: Path, task_id: str, split: str) -> dict[str, Any] | None:
    path = _task_dir(root, task_id, split) / "summary.json"
    if not path.is_file():
        return None
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return value if isinstance(value, dict) else None


def _summary_from_disk(
    args: argparse.Namespace,
    task_id: str,
    split: str,
    summary: dict[str, Any],
) -> dict[str, Any]:
    error = summary.get("error")
    return {
        "env_id": args.env_id,
        "task_id": task_id,
        "split": split,
        "model": args.model_id,
        "reward": summary.get("episode_return", 0.0),
        "terminated": bool(summary.get("terminated", False)),
        "truncated": bool(summary.get("truncated", False)),
        "output_dir": str(_task_dir(args.log_root, task_id, split).resolve()),
        "error": error,
    }


def _pending_tasks(
    tasks: list[tuple[str, str]],
    args: argparse.Namespace,
) -> tuple[list[tuple[str, str]], list[dict[str, Any]]]:
    pending = []
    resumed = []
    for task_id, split in tasks:
        summary = _load_summary(args.log_root, task_id, split)
        if summary is None:
            pending.append((task_id, split))
        else:
            resumed.append(_summary_from_disk(args, task_id, split, summary))
    return pending, resumed


def _redacted_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    redacted = copy.deepcopy(messages)
    for message in redacted:
        for part in message.get("content", []) or []:
            image_url = part.get("image_url") if isinstance(part, dict) else None
            if isinstance(image_url, dict) and str(image_url.get("url", "")).startswith(
                "data:image/"
            ):
                image_url["url"] = "data:image/png;base64,[omitted]"
    return redacted


async def _run_task(
    args: argparse.Namespace,
    task_id: str,
    split: str,
    gym: Any,
    agent_cls: Any,
    executor_cls: Any,
) -> dict[str, Any]:
    from internal.computer_use.bridge import CuaLiteMiCUABridge
    from internal.computer_use.projection import MiCUAProjection
    from internal.computer_use.recorder import MiCUATrajectoryRecorder
    from lite.agents.core.agent.logger import TrajectoryLogger, build_trajectory_summary

    run_dir = _task_dir(args.log_root, task_id, split)
    if run_dir.exists():
        shutil.rmtree(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    log.info("START %s", task_id)

    env_kwargs = dict(args.env_kwargs)
    if args.max_steps is not None:
        env_kwargs["max_steps"] = args.max_steps
    required_tools = ["code_exec", "response", "terminate"]
    env_kwargs["extra_tools"] = list(
        dict.fromkeys([*(env_kwargs.get("extra_tools") or []), *required_tools])
    )
    env_kwargs = gym.finalize_env_kwargs(env_kwargs)
    env = None
    bridge = None
    recorder = None
    error = None
    retryable_error = True
    observation = None
    completion_started = False
    started = time.monotonic()
    try:
        env = await asyncio.to_thread(
            gym.make,
            f"{args.env_id}@{task_id}",
            **env_kwargs,
        )
        observation = await env.reset()
        if not observation.text:
            raise RuntimeError("No instruction returned on env.reset()")
        if not observation.image:
            raise RuntimeError("MI-CUA requires a screenshot on env.reset()")
        bridge = CuaLiteMiCUABridge(
            env,
            observation.image,
            asyncio.get_running_loop(),
        )
        executor = executor_cls(
            bridge.run_bash,
            code_exec_timeout_s=300.0,
            bash_timeout_s=120.0,
            pyautogui_pause=0.5,
            feedback_head_chars=1200,
            feedback_tail_chars=2000,
        )
        features = {
            "enable_bash": True,
            "enable_batch_actions": True,
            "enable_ask_user": False,
            "enable_screenshot_action": True,
            "enable_intent": True,
            "enable_todo": True,
            "todo_diff_snapshot": True,
            "enable_notes": True,
            "micro_compaction": True,
            "llm_compaction": True,
            "img_keep_n": 5,
            "img_interval": 10,
        }
        agent = agent_cls(
            model_name=args.model_id,
            llm_base_url=args.model_base_url,
            api_key=args.api_key,
            features=features,
            max_steps=args.max_steps or env_kwargs.get("max_steps") or 150,
            history_n=args.history_n,
            max_tokens=args.max_tokens,
            top_p=args.top_p,
            temperature=args.temperature,
            thinking=args.enable_thinking,
            request_timeout=args.request_timeout,
            password=args.login_password,
            model_summary=args.model_summary,
            executor=executor,
        )
        agent.task_current_date = _task_current_date(args.computer_use_root, task_id)
        agent.reset(log)
        trajectory_logger = TrajectoryLogger(
            run_dir,
            save_video=False,
            env_id=args.env_id,
            task_id=task_id,
            provenance={"model_id": args.model_id, "model_base_url": args.model_base_url},
        )
        recorder = MiCUATrajectoryRecorder(
            env.metadata,
            observation.text,
            observation.image,
            trajectory_logger,
        )
        projection = MiCUAProjection()
        max_steps = args.max_steps or env_kwargs.get("max_steps") or 150
        for step_idx in range(max_steps):
            if bridge.current_image is None:
                raise RuntimeError("CUA-Lite returned no screenshot for the next MiCUA turn")

            # Ask MiCUA for the next program; its executor runs that program in the guest.
            predict_started = time.monotonic()
            response, control_actions = await asyncio.to_thread(
                agent.predict,
                observation.text,
                {"screenshot": bridge.current_image},
            )
            predict_duration = time.monotonic() - predict_started

            # Map terminal controls to CUA-Lite calls and consume the executed program step.
            projected = projection.project(response, control_actions)
            step = await bridge.complete_predict(projected.calls)

            # Persist this turn away from the shared event loop used by every rollout.
            await asyncio.to_thread(
                recorder.record,
                step_idx=step_idx,
                prompt_messages=_redacted_messages(agent.last_messages or []),
                response=response,
                actions=step.actions,
                step_result=step.result,
                predict_duration=predict_duration,
                act_duration=step.duration,
                model_saw_image=step_idx == 0
                or any(
                    isinstance(part, dict) and part.get("type") == "image_url"
                    for message in (agent.last_messages or [])[-1:]
                    for part in (message.get("content") or [])
                ),
            )
            if bridge.done:
                break
        else:
            bridge.mark_truncated()

        # Write the completed trajectory without blocking other active environments.
        sample = recorder.finish(
            bridge.episode_return,
            bridge.terminated,
            bridge.truncated,
        )
        completion_started = True
        await asyncio.to_thread(trajectory_logger.on_complete, sample)
    except Exception as exc:
        from lite.gym.errors import is_retryable

        error = f"{type(exc).__name__}: {exc}"
        retryable_error = is_retryable(exc)
    finally:
        if bridge is not None:
            bridge.close()
        if env is not None:
            try:
                await env.close()
            except Exception as exc:
                if error is None:
                    from lite.gym.errors import is_retryable

                    error = f"{type(exc).__name__}: {exc}"
                    retryable_error = is_retryable(exc)

    reward = bridge.episode_return if bridge is not None else None
    terminated = bridge.terminated if bridge is not None else False
    truncated = bridge.truncated if bridge is not None else False
    final_error = error or (bridge.error if bridge is not None else None)
    if final_error is not None:
        # on_complete writes summary.json before its remaining artifacts, and close runs
        # afterward. A failed attempt must not retain that resolved-task marker.
        summary_path = run_dir / "summary.json"
        if completion_started and summary_path.is_file():
            summary_path.unlink()
        (run_dir / "error.txt").write_text(final_error + "\n", encoding="utf-8")
        if not retryable_error:
            (run_dir / "summary.json").write_text(
                json.dumps(
                    build_trajectory_summary(
                        n_turns=len(recorder.steps) if recorder is not None else 0,
                        episode_return=reward or 0.0,
                        terminated=terminated,
                        truncated=truncated,
                        duration_seconds=round(time.monotonic() - started, 2),
                        error=final_error,
                    ),
                    indent=2,
                )
                + "\n",
                encoding="utf-8",
            )
        log.error("FAIL  %s %s", task_id, final_error)
    else:
        log.info("DONE  %s episode_return=%s", task_id, reward)
    return {
        "env_id": args.env_id,
        "task_id": task_id,
        "split": split,
        "model": args.model_id,
        "reward": reward,
        "terminated": terminated,
        "truncated": truncated,
        "output_dir": str(run_dir.resolve()),
        "error": final_error,
    }


def _write_report(
    root: Path,
    args: argparse.Namespace,
    summaries: list[dict[str, Any]],
) -> None:
    root.mkdir(parents=True, exist_ok=True)
    from lite.infer.rollout import TaskSpec, build_runtime_stamp, print_results

    specs = [
        TaskSpec(summary["task_id"], summary["env_id"], summary["split"]) for summary in summaries
    ]
    results = [
        {
            "task": summary["task_id"],
            "env_id": summary["env_id"],
            "group_idx": index,
            "sample_idx": 0,
            "turns": 0,
            "episode_return": summary["reward"] or 0.0,
            "terminated": summary["terminated"],
            "truncated": summary["truncated"],
            "stop_reason": None,
            "error": summary["error"],
        }
        for index, summary in enumerate(summaries)
    ]
    stats = print_results(results, specs, group_size=1)
    report = {
        "config": {
            "env_id": args.env_id,
            "model": args.model_id,
            "model_base_url": args.model_base_url,
            "computer_use_root": str(args.computer_use_root.expanduser().resolve()),
            "env_kwargs": args.env_kwargs,
            **build_runtime_stamp(),
        },
        "stats": stats,
        "tasks": summaries,
    }
    (root / "summary.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2, default=str) + "\n",
        encoding="utf-8",
    )
    print(f"Summary saved to {root / 'summary.json'}")


async def _run(args: argparse.Namespace) -> dict[str, Any]:
    if args.env_id not in {"lite.osworld", "osworld_2"}:
        raise ValueError(
            "computer_use supports --env-id lite.osworld and osworld_2; "
            "other envs must first expose equivalent execution through CUA-Lite"
        )
    if args.max_attempts < 1:
        raise ValueError("--max-attempts must be at least 1")
    if args.head is not None and args.sample is not None:
        raise ValueError("--head and --sample are mutually exclusive")
    _merge_run_config(args)
    os.environ["CUA_LITE_ENV_SERVER_URL"] = args.env_server_url
    from lite import gym

    tasks = _select_tasks(gym, args)
    agent_cls, executor_cls = _load_computer_use(args.computer_use_root)
    asyncio.get_running_loop().set_default_executor(
        ThreadPoolExecutor(
            max_workers=max(1, args.concurrency),
            thread_name_prefix="computer-use-v2-eval",
        )
    )
    summaries: list[dict[str, Any]] = []
    for attempt in range(1, args.max_attempts + 1):
        pending, resumed = _pending_tasks(tasks, args)
        if resumed:
            print(f"Resuming: skipped {len(resumed)} resolved task(s)")
        semaphore = asyncio.Semaphore(max(1, args.concurrency))

        async def run_one(task: tuple[str, str]) -> dict[str, Any]:
            async with semaphore:
                return await _run_task(
                    args,
                    task[0],
                    task[1],
                    gym,
                    agent_cls,
                    executor_cls,
                )

        new = list(await asyncio.gather(*(run_one(task) for task in pending)))
        summaries = resumed + new
        _write_report(args.log_root, args, summaries)
        remaining, _ = _pending_tasks(tasks, args)
        if not remaining:
            break
        if attempt < args.max_attempts:
            print(f"\n=== Retry attempt {attempt + 1}/{args.max_attempts} ===\n")
    failed = [summary for summary in summaries if summary["error"] is not None]
    return {
        "num_tasks": len(summaries),
        "num_succeeded": len(summaries) - len(failed),
        "num_failed": len(failed),
        "status": "error" if failed else "completed",
    }


def main() -> None:
    from lite.utils.logging import setup_logging

    setup_logging()
    args = _parse_args()
    summary = asyncio.run(_run(args))
    if summary["status"] == "error":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
