#!/usr/bin/env python3
"""osworld (v1) in-container eval server — runs INSIDE `cua-lite/osworld` (the container's
Linux userspace, OUTSIDE the guest VM).

Hosts OSWorld v1's `desktop_env` + `osworld_evaluation_examples` here so the cua-lite HOST
needs ZERO `desktop_env` (eval-in-container, the androidworld pattern). Attaches to the guest
VM's Flask server at the qemu-docker guest IP (20.20.20.21):5000 and exposes a thin JSON HTTP-RPC the host drives:

  GET  /healthz                 -> {ok, vm_ready}
  POST /reset  {domain,task_id} -> grow the guest root + set the guest pip index (if configured)
                + load the task JSON + dte.reset(task)
                -> {instruction, screenshot_b64}
  POST /step   {cmd, pause}     -> dte.step(cmd, pause) -> {ok}
  POST /code_exec {code, timeout} -> run one Python program on the GUEST desktop
                (nothing injected) -> {output, returncode}
  POST /screenshot              -> {screenshot_b64}
  POST /evaluate                -> {reward}
  POST /close                   -> {ok}

Baked into the image at /usr/local/bin/server.py; the host bind-mounts the checked-in copy
over it and `docker exec -d`'s it once the VM's :5000 answers.

Config via env (set at `docker run`): SCREEN_W/SCREEN_H (1920/1080), CLIENT_PASSWORD
(password), CACHE_DIR (/root/.cache), SERVER_PORT (6000), GUEST_PIP_INDEX_URL (unset).
No cua-lite imports.
"""
from __future__ import annotations

import base64
import io
import json
import os
import secrets
import threading
from typing import Any

import traceback

import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel

_SCREEN_W = int(os.environ.get("SCREEN_W", "1920"))
_SCREEN_H = int(os.environ.get("SCREEN_H", "1080"))
_CLIENT_PASSWORD = os.environ.get("CLIENT_PASSWORD", "password")
_CACHE_DIR = os.environ.get("CACHE_DIR", "/root/.cache")
_SERVER_PORT = int(os.environ.get("SERVER_PORT", "6000"))
_GUEST_PIP_INDEX_URL = os.environ.get("GUEST_PIP_INDEX_URL", "")
_VM_HOST = os.environ.get("VM_HOST", "20.20.20.21")  # qemu-docker guest IP (DNAT target); NOT localhost
_VM_SERVER_PORT = 5000
_VM_CHROMIUM_PORT = 9222
_VM_VLC_PORT = 8080

app = FastAPI(title="cua-lite osworld (v1) in-container eval server")
_env: Any = None
_lock = threading.Lock()


@app.exception_handler(Exception)
async def _all_exc(request: Request, exc: Exception) -> JSONResponse:
    # Surface the in-container traceback in the RPC response (else the host sees a bare 500).
    return JSONResponse(status_code=500, content={"error": str(exc), "traceback": traceback.format_exc()[-2500:]})


def _task_json(domain: str, task_id: str) -> dict:
    import osworld_evaluation_examples
    d = os.path.dirname(osworld_evaluation_examples.__file__)
    path = os.path.join(d, "examples", domain, f"{task_id}.json")
    if not os.path.exists(path):
        raise HTTPException(status_code=404, detail=f"task JSON not found: {path}")
    return json.load(open(path))


def _attached_desktop_env():
    from desktop_env.desktop_env import DesktopEnv
    from desktop_env.controllers.python import PythonController
    from desktop_env.controllers.setup import SetupController

    class _Attached(DesktopEnv):
        def __init__(self):
            # Replicate DesktopEnv.__init__ MINUS create_vm_manager_and_provider — the docker
            # provider connects to docker.sock eagerly, which doesn't exist inside this container
            # (and we never use the provider: _start_emulator attaches, close no-ops). Pinned
            # dist, so this mirror is stable. NOT a monkeypatch — a clean subclass override.
            self.region = None
            self.provider_name = "docker"
            self.enable_proxy = False
            self.client_password = _CLIENT_PASSWORD or "password"
            self.screen_width, self.screen_height = _SCREEN_W, _SCREEN_H
            self.server_port, self.chromium_port, self.vnc_port, self.vlc_port = 5000, 9222, 8006, 8080
            self.current_use_proxy = False
            self.manager, self.provider = None, None
            self.os_type = "Ubuntu"
            self.is_environment_used = False
            self.path_to_vm = "__attached__"
            self.snapshot_name = "init_state"
            self.cache_dir_base = _CACHE_DIR
            self.headless = False
            self.require_a11y_tree = False
            self.require_terminal = False
            self._start_emulator()
            self.instruction = None
            self.action_space = "pyautogui"
            self._traj_no, self._step_no, self.action_history = -1, 0, []

        def _start_emulator(self):
            self.vm_ip = _VM_HOST
            self.server_port = _VM_SERVER_PORT
            self.chromium_port = _VM_CHROMIUM_PORT
            self.vlc_port = _VM_VLC_PORT
            self.vnc_port = 0
            self.controller = PythonController(vm_ip=self.vm_ip, server_port=self.server_port)
            self.setup_controller = SetupController(
                vm_ip=self.vm_ip, server_port=self.server_port,
                chromium_port=self.chromium_port, vlc_port=self.vlc_port,
                cache_dir=self.cache_dir_base, client_password=self.client_password,
                screen_width=self.screen_width, screen_height=self.screen_height)

        def _revert_to_snapshot(self):
            # Attach model has no snapshot + no provider. reset() marks the env dirty before setup,
            # so a setup-retry re-enters reset()'s revert branch → provider.revert_to_snapshot(None)
            # → crash (masking the real setup error). No-op: reset() re-attaches via _start_emulator()
            # right after this; one trajectory per freshly-booted, reaped container — nothing to revert.
            pass

        def close(self):
            pass

    return _Attached()


def _encode_screenshot(obs: Any) -> str | None:
    if obs is None:
        return None
    from PIL import Image
    import numpy as np
    if isinstance(obs, (bytes, bytearray)):
        return base64.b64encode(bytes(obs)).decode()
    buf = io.BytesIO()
    if isinstance(obs, Image.Image):
        obs.save(buf, format="PNG")
    elif isinstance(obs, np.ndarray):
        Image.fromarray(obs).save(buf, format="PNG")
    else:
        return None
    return base64.b64encode(buf.getvalue()).decode()


class ResetBody(BaseModel):
    domain: str
    task_id: str


class StepBody(BaseModel):
    cmd: str
    pause: float = 0


class CodeExecBody(BaseModel):
    code: str
    timeout: float


# ── boot-time guest root expansion ───────────────────────────────────────────
# Both pinned images boot a 50 GiB sda whose root partition (sda3, ext4) stops at
# 29.5 GiB; the rest is unpartitioned, and DISK_SIZE does not reach it (it only
# creates a data disk QEMU never attaches). The osworld_2 root boots 95% full and
# reaches 97-98% once snap auto-refresh runs; the osworld root boots 71% full.
# Tasks that render or convert media can exhaust that, and a full root breaks
# code_exec three ways at once: the guest's /run_bash_script cannot create its
# tempfile, the envelope write fails, and an empty envelope reads back as a parse
# error. Growing sda3 to 49.5 GiB before task setup writes anything removes the
# margin problem. This departs from upstream (see the README), so a failed grow
# fails /reset: no task may score on the smaller root unnoticed.
#
# The script hardcodes that partition layout, so a new image must be rechecked. It
# runs through the guest's /execute as the desktop user, under that route's 120 s
# cap. With no tty, sudo ties its ticket to the parent PID, and bash execs a
# script's final command, so a final `sudo -n` would run under a different parent
# and lose the ticket: `df` must stay last.
_ROOT_GROW_SCRIPT = r"""set -euo pipefail
printf '%s\n' "$1" | sudo -S -p '' -v
printf ', +\n' | sudo -n sfdisk --no-reread --no-tell-kernel -N 3 /dev/sda
sudo -n partx --update --nr 3 /dev/sda
sudo -n resize2fs /dev/sda3
df -BG /
"""


def _run_guest_reset_script(label: str, script: str, *args: str) -> None:
    """Run one /reset script through the guest's ``/execute``; raise if it did not succeed."""
    import requests

    r = requests.post(
        f"http://{_VM_HOST}:{_VM_SERVER_PORT}/execute",
        json={"command": ["bash", "-c", script, label, *args]},
        timeout=(10, 150),  # the guest route caps the script itself at 120 s
    )
    r.raise_for_status()
    payload = r.json()
    if payload["returncode"] != 0:
        raise RuntimeError(f"guest {label} failed: {payload['error'][-400:]}")


def _grow_guest_root() -> None:
    """Run :data:`_ROOT_GROW_SCRIPT` on the guest; raise if it did not succeed."""
    _run_guest_reset_script("root grow", _ROOT_GROW_SCRIPT, _CLIENT_PASSWORD)


# ── reset-time guest pip index ───────────────────────────────────────────────
# Optional (GUEST_PIP_INDEX_URL), for networks where public PyPI is too slow for
# task setup (120 s per command by default). Points every pip run as the desktop
# user, in setup and code_exec alike, at that index unless a command passes
# --index-url. A failed write fails /reset: no task scores on the wrong index.
_PIP_CONFIG_SCRIPT = r"""set -eu
mkdir -p /home/user/.config/pip
printf '[global]\nindex-url = %s\n' "$1" > /home/user/.config/pip/pip.conf
"""


def _write_guest_pip_config() -> None:
    """Run :data:`_PIP_CONFIG_SCRIPT` on the guest if an index is set; raise if it failed."""
    if _GUEST_PIP_INDEX_URL:
        _run_guest_reset_script("pip config", _PIP_CONFIG_SCRIPT, _GUEST_PIP_INDEX_URL)


# ── guest-side program runner ────────────────────────────────────────────────
# Writes the program to a temp file and runs it with the guest's ``python3`` on
# the desktop the agent sees, then reports its output and exit status. The source
# travels base64-encoded inside a bash script sent to the guest's
# ``/run_bash_script``: base64 has no quote or heredoc-delimiter characters, so
# no program text can break the framing.
#
# NOTHING IS INJECTED. This runner does not bind helper names, patch pyautogui,
# or impose a coordinate space — which names exist and what they mean is the
# calling bridge's contract with its model, not this transport's. A caller that
# wants normalized coordinates or a ``bash()`` sugar fn prepends its own prelude
# to the program it sends.
#
# The program writes to a file, not to the route's own pipe: a background process
# it leaves behind inherits that descriptor, and a pipe it holds open would hold
# the whole request open with it. stdout and stderr share the one file, so the
# output reads in the order it was written. The envelope (exit status plus the
# base64 output) goes to a guest file too, read back after the route answers:
# v1's image raises a NameError (``_append_event``) AFTER running the script and
# answers 500 with none of its output, so the route's answer cannot carry it.
_PROGRAM_HERE = "__LITE_PROGRAM__"

#: Cap on the output echoed back, in bytes. A program that prints a 200MB dump
#: must not turn into a 270MB JSON line.
_OUTPUT_LIMIT_BYTES = 128 * 1024

#: Appended to output that hit :data:`_OUTPUT_LIMIT_BYTES`, so a cut result is
#: never mistaken for a complete one. The cut keeps the HEAD, where a caller's own
#: leading framing lives.
_TRUNCATION_MARKER = "[lite] output limit reached; further output dropped."


def _exec_script(code: str, timeout: float) -> tuple[str, str]:
    """Build the guest bash script for one program; return ``(script, envelope_path)``.

    ``-u`` because a killed process never flushes: buffered, everything an overrun
    program printed would die with it. ``timeout -k`` escalates to SIGKILL so a
    program that ignores SIGTERM cannot outlive its budget, and then exits 137
    instead of 124; the elapsed time tells that overrun apart from a program killed
    early by something else (the OOM killer), which keeps its own 137.
    """
    base = f"/tmp/lite_code_exec_{secrets.token_hex(16)}"
    program_b64 = base64.b64encode(code.encode()).decode()
    budget = int(timeout)
    script = f"""set -u
base={base}
trap 'rm -f "$base.prog" "$base.out"' EXIT
cd "${{HOME:-/tmp}}" 2>/dev/null || cd /tmp
base64 -d > "$base.prog" <<'{_PROGRAM_HERE}'
{program_b64}
{_PROGRAM_HERE}
SECONDS=0
timeout -k 5 {budget} python3 -u "$base.prog" > "$base.out" 2>&1
rc=$?
if [ "$rc" -eq 137 ] && [ "$SECONDS" -ge {budget} ]; then rc=124; fi
encoded=$(
  if [ "$(wc -c < "$base.out")" -gt {_OUTPUT_LIMIT_BYTES} ]; then
    head -c {_OUTPUT_LIMIT_BYTES} "$base.out"
    printf '\\n{_TRUNCATION_MARKER}\\n'
  else
    cat "$base.out"
  fi | base64 | tr -d '\\n'
)
printf '%s %s\\n' "$rc" "$encoded" > "$base.env"
"""
    return script, f"{base}.env"


def _run_guest_program(code: str, timeout: float) -> dict:
    """Run one Python program on the guest desktop; return its output + status.

    Posts straight to the guest's own ``/run_bash_script`` instead of calling
    ``PythonController.run_bash_script``: that method, the same in v1's pin and
    in V2, re-sends the request after a non-200 or a dropped connection, which
    could run a program twice. The route writes the script to a temp file and
    runs it under ``/bin/bash``. Its answer is not the result (see the runner
    comment above): the envelope file is, read back and removed through the
    guest's ``/execute``, the route every pyautogui action already takes.

    Every failure that belongs to the PROGRAM — syntax error, traceback,
    non-zero exit, timeout — comes back as data with a returncode, never as a
    500, so the model sees what its own script did. Only a transport break or a
    script that left no envelope raises.

    The waits nest OUTWARD around the program's own timeout: the route's
    ``subprocess.run`` gets +10s (the script's ``timeout`` already killed the
    program, leaving only envelope framing), the run request +20s, and the host
    gives up last at +30s. The envelope read in between is a ``cat`` with 10s of
    its own, so a healthy guest answers long before the host stops waiting.
    """
    import requests

    script, envelope_path = _exec_script(code, timeout)
    guest = f"http://{_VM_HOST}:{_VM_SERVER_PORT}"
    run = requests.post(
        f"{guest}/run_bash_script",
        json={"script": script, "timeout": int(timeout) + 10},
        timeout=(10, int(timeout) + 20),
    )
    read = requests.post(
        f"{guest}/execute",
        json={"command": ["bash", "-c", f"cat {envelope_path} && rm -f {envelope_path}"]},
        timeout=10,
    )
    payload = read.json() if read.status_code == 200 else None
    if payload is None or payload["returncode"] != 0:
        raise RuntimeError(
            "guest program left no result; /run_bash_script returned "
            f"{run.status_code}: {run.text[:2000]}"
        )
    return _parse_exec_envelope(payload["output"])


def _parse_exec_envelope(envelope: str) -> dict:
    """Decode the ``<returncode> <base64 output>`` line the script wrote."""
    rc, _, encoded = envelope.strip().partition(" ")
    return {
        "returncode": int(rc),
        "output": base64.b64decode(encoded).decode("utf-8", "replace"),
    }


@app.get("/healthz")
def healthz() -> dict:
    import requests
    vm_ready = False
    try:
        vm_ready = requests.get(f"http://{_VM_HOST}:{_VM_SERVER_PORT}/screenshot", timeout=(3, 3)).status_code == 200
    except Exception:
        pass
    return {"ok": True, "vm_ready": vm_ready, "env_ready": _env is not None}


@app.post("/reset")
def reset(body: ResetBody) -> dict:
    global _env
    with _lock:
        task = _task_json(body.domain, body.task_id)
        # Before the task's setup writes anything; either one failing fails the reset.
        _grow_guest_root()
        _write_guest_pip_config()
        if _env is not None:
            try:
                _env.close()
            except Exception:
                pass
        _env = _attached_desktop_env()
        _env.reset(task_config=task)
        return {"instruction": task.get("instruction", ""),
                "screenshot_b64": _encode_screenshot(_env.controller.get_screenshot())}


@app.post("/step")
def step(body: StepBody) -> dict:
    if _env is None:
        raise HTTPException(status_code=409, detail="no active env; call /reset first")
    with _lock:
        _env.step(body.cmd, body.pause)
    return {"ok": True}


@app.post("/code_exec")
def code_exec(body: CodeExecBody) -> dict:
    """Run one Python program on the guest desktop; return its output + status.

    Shares ``_lock`` with ``/step`` and ``/reset``: a program drives the same
    desktop the pyautogui actions drive, so running one while an action is in
    flight would interleave two writers on one UI and make the trajectory
    unreproducible.
    """
    if _env is None:
        raise HTTPException(status_code=409, detail="no active env; call /reset first")
    with _lock:
        return _run_guest_program(body.code, body.timeout)


@app.post("/screenshot")
def screenshot() -> dict:
    if _env is None:
        raise HTTPException(status_code=409, detail="no active env")
    return {"screenshot_b64": _encode_screenshot(_env.controller.get_screenshot())}


@app.post("/evaluate")
def evaluate() -> dict:
    if _env is None:
        raise HTTPException(status_code=409, detail="no active env")
    with _lock:
        raw = _env.evaluate()
    # v1 evaluate() returns a float; mirror v2's tolerant extraction so both servers agree on the
    # contract (a dict result scores its ["score"], never a TypeError).
    reward = float(raw.get("score", 0.0)) if isinstance(raw, dict) else float(raw)
    return {"reward": reward}


@app.post("/close")
def close() -> dict:
    global _env
    with _lock:
        if _env is not None:
            try:
                _env.close()
            except Exception:
                pass
            _env = None
    return {"ok": True}


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=_SERVER_PORT, log_level="warning")
