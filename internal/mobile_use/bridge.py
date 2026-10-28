"""Harness-GUI device backend that drives a CUA-Lite environment.

``CuaLiteHarnessBridge`` stands in for Harness-GUI's ``GatewayBackend``, the
device ``tests/gateway_eval_runner.py`` hands to ``agent_loop.loop``. The harness
calls its synchronous device methods from a worker thread; each action becomes
one ``env.step`` scheduled on the eval's event loop. Like ``GatewayBackend`` it
has no ``verify_step``, so harness tools take their live-device branches rather
than the trace-replay ones.
"""

from __future__ import annotations

import asyncio
import contextlib
import os
import time
import uuid
from dataclasses import dataclass
from io import BytesIO
from typing import TYPE_CHECKING, Any

from PIL import Image

from lite.core.tools.action_space.geometry import MAX_NORM, clamp_norm, strict_norm_to_pixel
from lite.core.tools.calls import make_tool_call
from lite.core.tools.extra_tools import open_app_names_from_metadata

if TYPE_CHECKING:
    from lite.gym.types import LiteEnvObservation, LiteEnvStepResult


#: Localized and alternate app spellings the harness model uses, mapped onto the
#: name the Lite env's ``open_app`` enum carries.
#:
#: Lite's ``open_app`` schema enumerates exact English names and rejects anything
#: else before the action runs, while each benchmark's own launcher resolves a
#: wider set. Every entry here is one the SAME benchmark's pinned code also
#: resolves, so this bridge opens exactly the apps the official gateway opens and
#: no more — a name missing here still reaches the env and gets its error.
#:
#: Sources are the versions baked into the Lite images:
#:   androidworld ``d9c569f`` ``_PATTERN_TO_ACTIVITY`` (``re.match`` alternation),
#:   mobilegym ``36ba5f7`` ``MobileGymEnv.APP_NAME_MAP`` (same appId),
#:   mobileworld ``8ae5064`` ``APP_DICT``/``COMMON_APP_MAPPER`` (same package).
#: Kotlin-cased and non-ASCII-free variants that would collide across envs are
#: kept per-env for that reason: ``日历`` is a mobilegym calendar but not a
#: mobileworld one, and upstream mobileworld has no Chinese Calendar alias.
_APP_ALIASES: dict[str, dict[str, str]] = {
    "androidworld": {
        "activity tracker": "OpenTracks",
        "broccoli": "Broccoli APP",
        "broccoli recipe app": "Broccoli APP",
        "google chrome": "Chrome",
        "joplin app": "Joplin",
        "open tracks": "OpenTracks",
        "phone": "Dialer",
        "pro expense app": "Pro Expense",
        "recipe app": "Broccoli APP",
        "retro": "Retro Music",
        "retro player": "Retro Music",
        "simple calendar": "Simple Calendar Pro",
        "simple gallery": "Simple Gallery Pro",
        "simple sms": "Simple SMS Messenger",
        "system settings": "Settings",
        "tasks app": "Tasks",
        "vlc app": "VLC",
        "vlc player": "VLC",
    },
    "mobilegym": {
        "B站": "Bilibili",
        "Ebay": "eBay",
        "Google Maps": "Map",
        "Twitter": "X",
        "google map": "Map",
        "googlemap": "Map",
        "哔哩哔哩": "Bilibili",
        "备忘录": "Notes",
        "地图": "Map",
        "天气": "Weather",
        "小红书": "RedNote",
        "微信": "WeChat",
        "微信读书": "WeChat Reading",
        "指南针": "Compass",
        "支付宝": "Alipay",
        "文件": "File Manager",
        "文件管理": "File Manager",
        "日历": "Calendar",
        "时钟": "Clock",
        "浏览器": "Browser",
        "电话": "Phone",
        "短信": "SMS",
        "相册": "Gallery",
        "笔记": "Notes",
        "腾讯会议": "Tencent Meeting",
        "计算器": "Calculator",
        "设置": "Settings",
        "谷歌地图": "Map",
        "铁路12306": "12306",
    },
    "mobileworld": {
        "淘店": "Taodian",
        "设置": "Settings",
    },
}


@dataclass(frozen=True)
class _Foreground:
    """The fields Harness-GUI reads from ``devices.base.ForegroundInfo``."""

    app_name: str
    package: str | None = None


class CuaLiteHarnessBridge:
    """Adapt Harness-GUI's synchronous device API to an async Lite env."""

    def __init__(
        self,
        env: Any,
        loop: asyncio.AbstractEventLoop,
        observation: LiteEnvObservation,
        *,
        env_id: str | None = None,
    ) -> None:
        self._env = env
        self._loop = loop
        self._image = observation.image
        #: Sized once from the first frame, as ``GatewayBackend`` does.
        self.screen_size = _image_size(observation.image)
        #: The task's ``open_app`` enum, keyed case-insensitively, plus the
        #: benchmark aliases whose target this task actually advertises. A task
        #: that does not enable ``open_app`` advertises nothing, so it gets none.
        #: Both maps are keyed lowercase: the harness reports whatever casing the
        #: model wrote, while upstream resolves names case-insensitively.
        self._app_names = {
            name.lower(): name for name in open_app_names_from_metadata(env.metadata)
        }
        self._app_aliases = {
            alias.lower(): target
            for alias, target in _APP_ALIASES.get(env_id or "", {}).items()
            if target in set(self._app_names.values())
        }
        self.episode_return = 0.0
        self.terminated = False
        self.truncated = False
        #: First env-step failure; the harness loop stops once ``is_failed``.
        self.error: Exception | None = None
        self._active_call_id: str | None = None
        self._step_results: dict[str, tuple[LiteEnvStepResult, float]] = {}

    @property
    def current_image(self) -> bytes | None:
        return self._image

    @property
    def done(self) -> bool:
        return self.terminated or self.truncated

    # -- Tool-call bracketing: eval.py wraps every harness tool handler --

    def begin_tool_call(self, call_id: str) -> None:
        self._active_call_id = call_id

    def end_tool_call(self, *, observes_screen: bool) -> None:
        """Close the tool call, first giving a screen-observing call a fresh frame.

        ``GatewayBackend.screenshot`` re-reads device state for every observation,
        but a Lite env returns frames only from steps. A call that observes the
        screen without stepping the env (``wait``, ``screenshot``, an action the
        bridge rejected) therefore takes a ``screenshot`` step under its own call
        id. Like a failed gateway capture, a failed refresh leaves the call's own
        result alone; an env failure is kept in ``error`` and ends the loop.
        """
        if (
            observes_screen
            and self._active_call_id not in self._step_results
            and not self.done
            and self.error is None
        ):
            with contextlib.suppress(Exception):
                self._step(_tool_call("screenshot", {}))
        self._active_call_id = None

    def take_step_result(self, call_id: str) -> tuple[LiteEnvStepResult, float] | None:
        """Pop the env step ``call_id`` ran and its duration, or None if it ran none."""
        return self._step_results.pop(call_id, None)

    # -- Observation --

    def screenshot(self, local_path: str) -> str:
        if self._image is None:
            raise RuntimeError("CUA-Lite returned no screenshot")
        os.makedirs(os.path.dirname(local_path) or ".", exist_ok=True)
        with open(local_path, "wb") as output:
            output.write(self._image)
        return local_path

    def foreground(self) -> _Foreground:
        """Report 未知, mua-gateway's app name for backends without app state.

        Lite envs expose no foreground app, so the harness observation line reads
        处在未知界面中, as it does through the gateway for mobile_world.
        """
        return _Foreground(app_name="未知")

    # -- Actions --

    def click(self, pos, times: int = 1) -> None:
        self._step(_tool_call("tap", {"coordinate": _point(pos), "clicks": 2 if times == 2 else 1}))

    def long_press(self, pos) -> None:
        self._step(_tool_call("long_press", {"coordinate": _point(pos)}))

    def swipe(self, start, end) -> None:
        self._step(
            _tool_call("swipe", {"start_coordinate": _point(start), "coordinate": _point(end)})
        )

    def type_text(self, text, pos, *, clear: bool = True, enter: bool = False) -> None:
        """Tap ``pos``, type ``text``, and press Enter if asked, as one env step.

        Known limitation: Lite's ``type`` cannot clear a field, so ``clear`` (the
        harness default) is dropped and the text is appended where the gateway's
        android_world and mobile_gym replace the field's contents. Fixing it needs
        a Lite action-space change; it cannot be done from this bridge.
        """
        if not text:
            return
        calls = [_tool_call("tap", {"coordinate": _point(pos)})] if pos is not None else []
        calls.append(_tool_call("type", {"text": text}))
        if enter:
            calls.append(_tool_call("system_button", {"button": "Enter"}))
        self._step(*calls)

    def open_app(self, app_name: str) -> None:
        """Open ``app_name``, translating a harness spelling onto the enum's name.

        An unknown name is passed through unchanged: the env then rejects it with
        its own model-visible message, which is what the official gateway leaves
        the model with too.
        """
        app_name = self._app_names.get(app_name.lower()) or self._app_aliases.get(
            app_name.lower(), app_name
        )
        self._step(_tool_call("open_app", {"app_name": app_name}))

    def press_back(self) -> None:
        self._step(_tool_call("system_button", {"button": "Back"}))

    def press_home(self) -> None:
        self._step(_tool_call("system_button", {"button": "Home"}))

    def system_screenshot(self) -> None:
        """No-op, as on ``GatewayBackend``: there is no save-to-gallery screenshot."""

    def finish(self, content: str, status: str = "success") -> None:
        """Submit ``content`` as the answer whatever ``status`` says.

        ``GatewayBackend`` sends ``answer`` for both statuses, since QA tasks score
        the submitted text. Lite's ``response`` also ends the episode, and the
        harness loop stops after ``finished`` anyway.
        """
        self._step(_tool_call("response", {"text": content}))

    def terminate(self) -> LiteEnvStepResult:
        """End a still-live episode without an answer so the env scores its state.

        Stands in for the official runner's post-loop ``/eval``. ``success`` is
        what mobilegym needs to judge the episode; androidworld and mobileworld
        ignore the status.
        """
        return self._step(_tool_call("terminate", {"status": "success"}))

    # -- Lifecycle --

    def is_failed(self) -> bool:
        return self.error is not None

    def close(self) -> None:
        """No-op: the eval owns the env, as gateway_eval_runner owns the session."""

    def _step(self, *calls: dict[str, Any]) -> LiteEnvStepResult:
        """Run one env step from the harness thread and fold in its outcome.

        A model-visible tool error raises so the harness reports the action as
        failed; an env failure is also kept in ``error``, which ends the loop.
        """
        if self.error is not None:
            raise RuntimeError(f"CUA-Lite bridge failed: {self.error}")
        if self.done:
            raise RuntimeError("CUA-Lite episode has already ended")
        started = time.monotonic()
        try:
            result = asyncio.run_coroutine_threadsafe(
                self._env.step(list(calls)), self._loop
            ).result()
        except Exception as exc:
            self.error = exc
            raise
        if self._active_call_id is not None:
            self._step_results[self._active_call_id] = (result, time.monotonic() - started)
        if result.reward is not None:
            self.episode_return += result.reward
        self.terminated = result.terminated
        self.truncated = result.truncated
        frames = [image for tool_result in result.results for image in tool_result.images]
        if frames:
            self._image = frames[-1]
        errors = [tool_result.error for tool_result in result.results if tool_result.error]
        if errors:
            raise RuntimeError(errors[0])
        return result


def _tool_call(name: str, arguments: dict[str, Any]) -> dict[str, Any]:
    return make_tool_call(name, arguments, call_id=f"call_{uuid.uuid4().hex[:12]}")


def _point(point) -> list[int]:
    """Check one Harness-GUI ``[x, y]``, which is already on Lite's [0, MAX_NORM] scale.

    Projecting onto a MAX_NORM-wide surface is the canonical pair check plus
    rounding; out-of-range values are clamped, as ``GatewayBackend`` clamps to
    the screen edge.
    """
    x, y = strict_norm_to_pixel(point, MAX_NORM, MAX_NORM, clamp=False)
    return [clamp_norm(x), clamp_norm(y)]


def _image_size(image: bytes | None) -> tuple[int, int]:
    """Frame size in pixels, or ``GatewayBackend``'s (1080, 2400) when unreadable."""
    try:
        with Image.open(BytesIO(image)) as decoded:
            return decoded.size
    except Exception:
        return (1080, 2400)
