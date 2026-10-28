#!/usr/bin/env python3
"""Run Harness-GUI tasks through a CUA-Lite environment server.

Mirrors Harness-GUI's official ``tests/gateway_eval_runner.py`` with a CUA-Lite
env in place of mua-gateway: each task runs ``agent_loop.loop`` against a
``CuaLiteHarnessBridge`` device, and the run is logged, resumed, and summarized
like a ``scripts/rollout.py`` run (``<log-root>/<split>/<task>/sample_00``, with
the harness's own ``task.json`` record under ``sample_00/harness``).

Usage:
    uv run python internal/mobile_use/eval.py --env-id androidworld --splits eval \\
        --harness-root ../my_git/harness-gui --env-server-url http://<host>:<port> \\
        --model-base-url http://<model-host>/v1
"""

from __future__ import annotations

import argparse
import asyncio
import io
import json
import logging
import os
import random
import shutil
import sys
import threading
import traceback
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from typing import Any

from PIL import Image

# ``lite`` and ``internal`` import from the repo root, which running this file as
# a script does not put on sys.path.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import lite.gym as gym
from internal.mobile_use.bridge import CuaLiteHarnessBridge
from lite.agents.core.agent.hooks import SampleHook, SampleStepData
from lite.agents.core.agent.logger import TrajectoryLogger, build_trajectory_summary
from lite.agents.core.agent.utils.loop import build_lite_rl_sample, mark_steps_truncated
from lite.agents.core.agent.utils.messages import (
    build_initial_user_message,
    build_tool_result_message,
)
from lite.agents.types import PredictResult
from lite.core.messages.content import ASSISTANT_ROLE, INLINE_REASONING_PART, TEXT_PART
from lite.core.samples import LiteRLSample, LiteRLStep, LiteSample
from lite.core.tools.calls import make_tool_call
from lite.core.tools.results import make_tool_result
from lite.core.utils.filters import parse_filter
from lite.gym.errors import is_retryable
from lite.gym.types import LiteEnvStepResult
from lite.infer.rollout import (
    TaskSpec,
    build_runtime_stamp,
    collect_tasks,
    get_pending,
    print_results,
    rebuild_results,
    save_run_info,
    save_summary,
)
from lite.utils.logging import setup_logging

REPO_ROOT = Path(__file__).resolve().parents[2]
log = logging.getLogger(__name__)

#: Last-resort turn budget; ``gateway_eval_runner`` loops for ``max_steps or 50``.
#: mobileworld carries no task complexity, so it resolves to the harness's own
#: configured budget instead.
_DEFAULT_MAX_TURNS = 50
#: Env-side step cap. mua-gateway has none: the harness loop alone ends an
#: episode, and /eval scores whatever state it reached. The Lite env's cap only
#: has to stay out of the loop's reach; otherwise it truncates first, and
#: androidworld and mobilegym score truncation 0.
_ENV_MAX_STEPS = 1_000_000
#: Lite extra tools the bridge calls: ``open_app``, ``response`` for ``finished``,
#: and ``terminate`` for the post-loop scoring step.
_BRIDGE_EXTRA_TOOLS = ("open_app", "response", "terminate")
#: Options whose values stay out of run_info.txt's recorded command line;
#: ``build_runtime_stamp`` records only whether an env-server URL is set.
_REDACTED_OPTIONS = ("--api-key", "--env-server-url")


def _parse_args() -> argparse.Namespace:
    # No abbreviations, so _REDACTED_OPTIONS names every spelling of those options.
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
        allow_abbrev=False,
    )
    parser.add_argument("--env-id", default="androidworld")
    parser.add_argument("--task-id", default=None, help="Evaluate this one task.")
    parser.add_argument(
        "--splits",
        nargs="*",
        default=None,
        help="Task splits to evaluate when --task-id is omitted (default: all).",
    )
    parser.add_argument("--head", type=int, default=None, help="Keep the first N tasks.")
    parser.add_argument("--sample", type=int, default=None, help="Randomly sample N tasks.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--filter",
        dest="filter_expr",
        default=None,
        help="Python lambda on task metadata used to filter tasks.",
    )
    parser.add_argument("--model-id", default="base_model")
    parser.add_argument(
        "--max-attempts",
        type=int,
        default=3,
        help="Maximum evaluation attempts; each attempt reruns only unresolved tasks.",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=None,
        help="Harness turn budget for every task (default: the gateway's per-task budget).",
    )
    parser.add_argument("--concurrency", type=int, default=16)
    parser.add_argument(
        "--env-kwargs",
        type=json.loads,
        default={},
        help="JSON kwargs forwarded to gym.make(), e.g. '{\"step_timeout\": 180}'.",
    )
    parser.add_argument(
        "--harness-root",
        type=Path,
        default=os.environ.get("HARNESS_GUI_ROOT"),
        help="Harness-GUI source directory (or set HARNESS_GUI_ROOT); required.",
    )
    parser.add_argument(
        "--env-server-url",
        default=os.environ.get("CUA_LITE_ENV_SERVER_URL"),
        help="CUA-Lite environment server URL; required unless set in the environment.",
    )
    parser.add_argument(
        "--model-base-url",
        default=os.environ.get("HARNESS_MODEL_BASE_URL"),
        help="Harness model service base URL; required unless set in the environment.",
    )
    parser.add_argument(
        "--api-key",
        default=os.environ.get("HARNESS_MODEL_API_KEY") or os.environ.get("OPENAI_API_KEY"),
        help="Model API key (default: settings.yaml's, as the official runner uses).",
    )
    parser.add_argument(
        "--log-root",
        type=Path,
        default=REPO_ROOT / ".log" / "rollout" / "harness-gui_eval",
    )
    args = parser.parse_args()
    missing = [
        option
        for option, value in (
            ("--harness-root", args.harness_root),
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
    if args.task_id is not None and (args.filter_expr is not None or args.splits is not None):
        parser.error("--task-id pins one task; --filter/--splits don't apply")
    if args.head is not None and args.sample is not None:
        parser.error("--head and --sample are mutually exclusive")
    if args.max_attempts < 1 or args.concurrency < 1:
        parser.error("--max-attempts and --concurrency must be at least 1")
    if "max_steps" in args.env_kwargs:
        parser.error("set the turn budget with --max-steps; the env runs uncapped")
    args.harness_root = args.harness_root.expanduser().resolve()
    return args


def _load_harness(args: argparse.Namespace) -> tuple[Any, Any, _PerThreadTodoStore]:
    """Import Harness-GUI and configure it as ``gateway_eval_runner`` does.

    The registry keeps every harness tool, like the official runner. Each handler
    is bracketed so the bridge can attribute env steps to the tool call (see
    ``CuaLiteHarnessBridge.end_tool_call``); the two tools that hand control to a
    person are replaced, and the harness's process-wide todo store becomes
    per-episode.
    """
    if not (args.harness_root / "agent_loop.py").is_file():
        raise FileNotFoundError(
            f"Harness-GUI entrypoint not found: {args.harness_root / 'agent_loop.py'}"
        )
    sys.path.insert(0, str(args.harness_root))
    import agent_loop
    import memory.todo_store
    import tools.todo_tool
    from core.messages import ToolResult
    from core.registry import ToolRegistry

    # The official runner's config: settings.yaml (and its mcpServers) via
    # _bootstrap, with the model endpoint overridden.
    cfg = agent_loop._bootstrap()
    cfg.model = args.model_id
    cfg.llm_base_url = args.model_base_url
    if args.api_key:
        cfg.llm_api_key = args.api_key

    # The harness stores its todo list in a process-wide singleton that no
    # episode resets, and drives one episode per process. Both places that reach
    # it must see the per-thread store: todo_tool bound the name at import, the
    # context compressor imports it per call.
    todos = _PerThreadTodoStore(memory.todo_store.TodoStore)
    memory.todo_store.STORE = tools.todo_tool.STORE = todos

    def call_user(input, ctx, *, call_id=None):
        # The official handler hands the device to a doubao sub-agent
        # (utils/user_agent.handle_call_user); with the checkout's placeholder key
        # its first model call fails and the tool returns 执行完成 having changed
        # nothing. Return that outcome without the sub-loop, which would drive the
        # device through the unbracketed global registry and end the Lite episode
        # on its own `finished`.
        return ToolResult.ok("执行完成")

    def clarify(input, ctx, *, call_id=None):
        # The official handler answers through a doubao sub-agent
        # (utils/user_agent.handle_clarify) on a hardcoded endpoint this checkout
        # has no key for. Its own failure branch returns exactly this answer, so
        # reply with it directly instead of making the outbound request and
        # waiting for it to time out.
        answer = (input.get("options") or ["请按照任务能够完成的方式继续执行。"])[0]
        return f"user:{answer}"

    # The two tools that hand control to a person, replaced by the no-person
    # stand-ins above.
    replaced = {"call_user": call_user, "clarify": clarify}

    def bracket(tool):
        handler = replaced.get(tool.name, tool.handler)

        def wrapped(input, ctx, *, call_id=None):
            ctx.device.begin_tool_call(call_id)
            try:
                return handler(input, ctx, call_id=call_id)
            finally:
                ctx.device.end_tool_call(observes_screen=tool.observes_screen)

        return wrapped

    registry = ToolRegistry()
    for tool in agent_loop.REGISTRY.all():
        registry.register(replace(tool, handler=bracket(tool)))
    agent_loop.REGISTRY = registry
    return agent_loop, cfg, todos


def _turn_budget(args: argparse.Namespace, cfg: Any, task_id: str) -> int:
    """Harness turn budget for one task.

    Each env's own registry entry decides it, which is what the official runner
    loops for (``/task_initialize``'s ``max_steps or 50``). mobilegym carries a
    per-task ``max_steps`` from its manifest (15/30/45/60 by difficulty), the
    same budget the benchmark's own runner allocates; androidworld carries the
    task ``complexity`` its suite turns into ``int(10 * complexity)`` steps;
    mobileworld carries neither, so it runs on the harness's configured budget
    (``engine.operation.max_steps``, 100 in settings.yaml).
    """
    if args.max_steps is not None:
        return args.max_steps
    metadata = gym.registry.task_metadata(args.env_id, task_id)
    others = metadata.others if metadata is not None else {}
    if others.get("max_steps"):
        return int(others["max_steps"])
    if others.get("complexity"):
        return int(10 * others["complexity"])
    configured = (cfg.engine_config.get("operation") or {}).get("max_steps")
    return int(configured) if configured else _DEFAULT_MAX_TURNS


def _select_tasks(args: argparse.Namespace) -> list[TaskSpec]:
    if args.task_id is not None:
        catalog = gym.registry.task_ids(args.env_id)
        split = next((name for name, ids in catalog.items() if args.task_id in ids), None)
        if split is None:
            raise ValueError(f"unknown {args.env_id} task: {args.task_id}")
        return [TaskSpec(args.task_id, args.env_id, split)]
    catalog, task_ids = collect_tasks(
        args.env_id,
        splits=args.splits,
        head=args.head,
        sample=args.sample,
        filter_fn=parse_filter(args.filter_expr) if args.filter_expr else None,
        rng=random.Random(args.seed),
    )
    split_of = {task_id: split for split, ids in catalog.items() for task_id in ids}
    return [TaskSpec(task_id, args.env_id, split_of[task_id]) for task_id in task_ids]


class HarnessTrajectoryRecorder:
    """Record a Harness-GUI episode as a Lite trajectory for ``TrajectoryLogger``.

    Fed by the harness loop's callbacks: one RL step per assistant turn, one
    logged step per tool call (with the env step it ran, if any), and one image
    observation per screen the harness shows the model. The post-loop
    ``terminate`` is not a tool call; ``on_close`` credits its reward to the last
    turn.

    Eval-only: these rows carry the HARNESS tool surface (``click``, ``finished``,
    ``todo``) because that is what the model was shown and called, so they fail
    ``lite.infer.debug.log_contract``'s canonical-name requirement and must not
    be staged or exported as training data. Scores are unaffected — they come
    from the env's reward via ``sample_*/summary.json``, not from this row.
    """

    def __init__(
        self,
        metadata: Any,
        query: str,
        image: bytes | None,
        *,
        system_prompt: str,
        tools: list[dict[str, Any]],
        hook: SampleHook,
    ) -> None:
        self.sample = LiteSample(metadata=metadata)
        self.steps: list[LiteRLStep] = []
        self._system_prompt = system_prompt
        self._tools = tools
        self._hook = hook
        self._assistant: dict[str, Any] = {}
        self._image_index: int | None = None
        self._logged_steps = 0
        self._add_image(image)
        self.sample.messages.append(
            build_initial_user_message(query, has_image=self._image_index is not None)
        )

    def _add_image(self, image: bytes | None) -> None:
        if image is None:
            self._image_index = None
            return
        with Image.open(io.BytesIO(image)) as decoded:
            self.sample.images.append(decoded.convert("RGB"))
        self._image_index = len(self.sample.images) - 1

    def on_assistant(self, message: Any) -> None:
        """Record one assistant turn and the history it answered."""
        content = []
        if message.thinking:
            content.append({"type": INLINE_REASONING_PART, "text": message.thinking})
        if message.text:
            content.append({"type": TEXT_PART, "text": message.text})
        assistant: dict[str, Any] = {"role": ASSISTANT_ROLE}
        if content:
            assistant["content"] = content
        if message.tool_calls:
            assistant["tool_calls"] = [
                make_tool_call(call.name, call.input, call_id=call.id)
                for call in message.tool_calls
            ]
        # The Lite-form history stands in for the provider prompt; the exact
        # per-turn input (compressed, with notes and the app line) is in the
        # harness's own task.json.
        prompt = json.dumps(
            {"system": self._system_prompt, "messages": self.sample.messages, "tools": self._tools},
            ensure_ascii=False,
            indent=2,
            default=str,
        )
        self.sample.messages.append(assistant)
        self._assistant = assistant
        self.steps.append(
            LiteRLStep(
                prompt=prompt,
                image_indices=() if self._image_index is None else (self._image_index,),
                response=json.dumps(
                    message.raw or assistant, ensure_ascii=False, indent=2, default=str
                ),
            )
        )

    def on_tool_result(
        self,
        call_id: str,
        content: str,
        is_error: bool,
        step: tuple[LiteEnvStepResult, float] | None,
    ) -> None:
        """Record one tool result and log it as a step.

        ``step`` is the env result and duration of the call's bridge step, or None
        for a call that never reached the env (``todo``, a rejected argument, ...).
        """
        text, error = (None, content) if is_error else (content, None)
        if step is None:
            result = LiteEnvStepResult(results=[make_tool_result(call_id, text=text, error=error)])
            act_s = 0.0
        else:
            result, act_s = step
            for tool_result in result.results:
                tool_result.tool_call_id = call_id
        # A call that ended the episode gets no tool message, as in Lite's loops.
        if step is None or result.results or not (result.terminated or result.truncated):
            message = build_tool_result_message(call_id, (), text, error=error)
            if message is not None:
                self.sample.messages.append(message)
        rl_step = self.steps[-1]
        if result.reward is not None:
            rl_step.reward = float(result.reward)
        if result.truncated:
            mark_steps_truncated(self.steps)
        # Every call of a turn is logged against the frame the turn was decided on.
        seen = rl_step.image_indices[-1] if rl_step.image_indices else None
        self._hook.on_step(
            SampleStepData(
                step_idx=self._logged_steps,
                image=None if seen is None else self.sample.images[seen],
                predict_result=PredictResult(
                    lite_message=self._assistant, agent_message=self._assistant, step=rl_step
                ),
                step_result=result,
                actions=[
                    call for call in self._assistant.get("tool_calls", []) if call["id"] == call_id
                ],
                current_image_index=seen,
                timings={"act": act_s},
            )
        )
        self._logged_steps += 1

    def on_observation(self, image: bytes | None) -> None:
        """Record the screen the harness shows the model after a tool call."""
        self._add_image(image)
        if self._image_index is not None:
            self.sample.messages.append(build_tool_result_message(None, (self._image_index,)))

    def on_close(self, result: LiteEnvStepResult) -> None:
        """Credit the post-loop ``terminate``'s reward to the last turn."""
        if result.reward is not None:
            self.steps[-1].reward = float(result.reward)

    def finish(self, episode_return: float, terminated: bool, truncated: bool) -> LiteRLSample:
        if truncated:
            mark_steps_truncated(self.steps)
        return build_lite_rl_sample(
            trajectory=self.sample,
            steps=self.steps,
            episode_return=episode_return,
            terminated=terminated,
            truncated=truncated,
        )


class _PerThreadTodoStore:
    """Harness-GUI's todo store, one instance per eval thread.

    The harness keeps its todo list in a process-wide singleton that nothing
    resets between episodes, and its runner drives one episode per process. Here
    each episode's harness loop owns a pool thread from start to finish (its tool
    handlers and its context compression all run on that thread), so a
    thread-local store gives every episode the clean list the singleton's
    "会话级临时状态" docstring intends. ``reset`` runs at loop start.
    """

    def __init__(self, store_type: type) -> None:
        self._store_type = store_type
        self._local = threading.local()

    def reset(self) -> None:
        self._local.store = self._store_type()

    def __getattr__(self, name: str) -> Any:
        if not hasattr(self._local, "store"):
            self.reset()
        return getattr(self._local.store, name)


async def _run_task(
    args: argparse.Namespace,
    spec: TaskSpec,
    agent_loop: Any,
    cfg: Any,
    pool: ThreadPoolExecutor,
    todos: _PerThreadTodoStore,
) -> None:
    """Run one task through the Harness loop and resolve its sample dir.

    Success, or a non-retryable failure, writes ``summary.json``; a retryable
    failure leaves it absent so the next attempt reruns the task.
    """
    sample_dir = spec.sample_dir(args.log_root, 0)
    if sample_dir.exists():
        shutil.rmtree(sample_dir)
    log.info("START %s", spec.task_id)
    turns = _turn_budget(args, cfg, spec.task_id)
    env_kwargs = gym.finalize_env_kwargs(
        {
            **args.env_kwargs,
            "max_steps": _ENV_MAX_STEPS,
            "extra_tools": list(
                dict.fromkeys([*(args.env_kwargs.get("extra_tools") or []), *_BRIDGE_EXTRA_TOOLS])
            ),
        }
    )
    trajectory_logger = TrajectoryLogger(
        sample_dir,
        save_video=True,
        env_id=spec.env_id,
        task_id=spec.task_id,
        provenance={"model_id": args.model_id, "model_base_url": args.model_base_url},
    )
    env = None
    try:
        env = await asyncio.to_thread(gym.make, spec.env_key, **env_kwargs)
        observation = await env.reset()
        bridge = CuaLiteHarnessBridge(
            env, asyncio.get_running_loop(), observation, env_id=spec.env_id
        )
        recorder = HarnessTrajectoryRecorder(
            env.metadata,
            observation.text,
            observation.image,
            # Built per task, so the recorded date header is this episode's.
            system_prompt=agent_loop.PromptBuilder(
                agent_loop.REGISTRY, agent_loop.MemoryLoader(), agent_loop.SkillsLoader()
            ).build_system(),
            tools=agent_loop.REGISTRY.list_schemas(),
            hook=trajectory_logger,
        )
        callback_errors: list[Exception] = []

        def surface_errors(callback):
            # The harness swallows callback exceptions; keep them so the task fails
            # rather than finishing with a partial trajectory.
            def call(*callback_args):
                try:
                    callback(*callback_args)
                except Exception as exc:
                    callback_errors.append(exc)

            return call

        def on_tool_result(call_id: str, content: str, is_error: bool, _elapsed: float) -> None:
            recorder.on_tool_result(call_id, content, is_error, bridge.take_step_result(call_id))

        def on_step(_device_id: str, step: dict[str, Any], _call_id: str) -> None:
            # The harness captures the screen after these tools, and the bridge
            # serves its current frame, so record that frame now.
            name = step["plan"]["action"]
            if agent_loop.REGISTRY.has(name) and agent_loop.REGISTRY.get(name).observes_screen:
                recorder.on_observation(bridge.current_image)

        def run_episode() -> None:
            # Fresh todo list for this episode, on the thread that will run it.
            todos.reset()
            agent_loop.loop(
                observation.text,
                cfg=cfg,
                device=bridge,
                max_turns=turns,
                output_dir=str(sample_dir / "harness"),
                on_assistant=surface_errors(recorder.on_assistant),
                on_tool_result=surface_errors(on_tool_result),
                on_step=surface_errors(on_step),
                stop_check=lambda: bridge.done or bool(callback_errors),
            )

        await asyncio.get_running_loop().run_in_executor(pool, run_episode)
        if bridge.error is not None:
            raise bridge.error
        if callback_errors:
            raise callback_errors[0]
        if not bridge.done:
            # The official runner calls /eval however the loop ended; a Lite env
            # scores only on a terminal step, so end the live episode here. A loop
            # that used every turn is still reported as a budget cut.
            recorder.on_close(await asyncio.to_thread(bridge.terminate))
            if len(recorder.steps) >= turns:
                bridge.terminated, bridge.truncated = False, True
        await asyncio.to_thread(
            trajectory_logger.on_complete,
            recorder.finish(bridge.episode_return, bridge.terminated, bridge.truncated),
        )
    except Exception as exc:
        error = "".join(traceback.format_exception(exc))
        log.error("FAIL  %s %s: %s", spec.task_id, type(exc).__name__, exc)
        sample_dir.mkdir(parents=True, exist_ok=True)
        (sample_dir / "error.txt").write_text(error, encoding="utf-8")
        if not is_retryable(exc):
            summary = build_trajectory_summary(
                n_turns=0, episode_return=0.0, terminated=False, truncated=False, error=error
            )
            (sample_dir / "summary.json").write_text(json.dumps(summary), encoding="utf-8")
        return
    finally:
        if env is not None:
            try:
                await env.close()
            except Exception:
                log.warning("env.close() failed for %s", spec.task_id, exc_info=True)
    log.info("DONE  %s episode_return=%s", spec.task_id, bridge.episode_return)


async def _run(args: argparse.Namespace) -> bool:
    """Evaluate the selected tasks; True when every task resolved without error."""
    os.environ["CUA_LITE_ENV_SERVER_URL"] = args.env_server_url
    specs = _select_tasks(args)
    config = {
        "env_id": args.env_id,
        "model": args.model_id,
        "model_base_url": args.model_base_url,
        "harness_root": str(args.harness_root),
        "env_kwargs": args.env_kwargs,
        "splits": args.splits,
        **build_runtime_stamp(),
    }
    redacted_argv = list(sys.argv)
    for index, value in enumerate(redacted_argv):
        option = value.split("=", 1)[0]
        if option not in _REDACTED_OPTIONS:
            continue
        if "=" in value:
            redacted_argv[index] = f"{option}=<redacted>"
        elif index + 1 < len(redacted_argv):
            redacted_argv[index + 1] = "<redacted>"
    argv, sys.argv = sys.argv, redacted_argv
    try:
        save_run_info(
            args.log_root,
            **config,
            head=args.head,
            sample=args.sample,
            seed=args.seed,
            filter=args.filter_expr,
            concurrency=args.concurrency,
            max_attempts=args.max_attempts,
        )
    finally:
        sys.argv = argv

    agent_loop, cfg, todos = _load_harness(args)
    # Each admitted task holds a thread for its whole Harness loop. Loops get their
    # own pool, sized so none queue behind the semaphore while their reset
    # instances hit the server idle TTL, and kept apart from asyncio's default
    # executor, which the to_thread calls and env-client DNS lookups still need.
    pool = ThreadPoolExecutor(max_workers=args.concurrency, thread_name_prefix="harness-gui-eval")
    semaphore = asyncio.Semaphore(args.concurrency)

    async def run_one(spec: TaskSpec) -> None:
        async with semaphore:
            await _run_task(args, spec, agent_loop, cfg, pool, todos)

    for attempt in range(1, args.max_attempts + 1):
        pending = [spec for spec, _ in get_pending(args.log_root, specs, 1)]
        if attempt > 1:
            if not pending:
                break
            print(f"\n=== Retry attempt {attempt}/{args.max_attempts} ===\n")
        elif len(pending) < len(specs):
            print(f"Resuming: skipped {len(specs) - len(pending)} resolved task(s)")
        await asyncio.gather(*(run_one(spec) for spec in pending))
        results = rebuild_results(args.log_root, specs, 1)
        stats = print_results(results, specs, group_size=1)
        save_summary(
            args.log_root / "summary.json",
            results=results,
            stats=stats,
            specs=specs,
            **config,
            group_size=1,
        )
    if get_pending(args.log_root, specs, 1):
        print(f"\n=== Max attempts ({args.max_attempts}) reached, some tasks incomplete ===\n")
    return not any(result["error"] for result in results)


def main() -> None:
    setup_logging()
    args = _parse_args()
    if not asyncio.run(_run(args)):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
