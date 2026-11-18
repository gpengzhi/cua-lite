"""webharbor.v1 per-episode container pair: the upstream site image + a browser sidecar.

One episode = two containers sharing ONE network and PID namespace:

* **site** -- the unmodified upstream per-site image ``wildawm/webharbor:<site>-v1``.
  Its entrypoint resets the site DB from the seed, snapshots
  ``/var/lib/webharbor/initial.db``, starts the site's own idle Chromium (nothing
  drives it; the agent's browser is the sidecar) and serves the mirror on the task's
  registered port. It owns the namespaces, publishes the one host port, is the
  reaper-visible ``external_resource_id``, and is where ``runtime/grade.py`` runs
  the verifier.
* **browser** -- ``cua-lite/webharbor.webvoyager`` with its entrypoint replaced by
  the bind-mounted ``runtime/`` (``browser_entrypoint.sh`` -> ``browser_server.py``).
  ``--network``/``--pid container:<site>`` make the mirror ``http://localhost:<port>``
  exactly as the task instruction says, and make the sidecar's processes die with the
  site container's PID 1; it is ``--rm``. Its name deliberately does NOT match the
  reaper's ``-webharbor.v1-`` pattern, so it is never reaped on its own.

Run: not directly. Imported by ``lite/gym/envs/webharbor/v1/main.py``.
"""

from __future__ import annotations

import json
import logging
import os
import subprocess
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, ClassVar

import requests

from lite.gym.container import LiteContainerBase
from lite.gym.errors import CapacityExhausted, TrueInfraFailure, WebHarborVerifierError
from lite.gym.utils.backend.docker import _rm_argv, docker_rm_f, docker_run_detached
from lite.gym.utils.backend.ports import allocate_ports
from lite.gym.utils.config.identity import EnvIdentity
from lite.gym.utils.config.naming import format_container_name

logger = logging.getLogger(__name__)

RUNTIME_DIR = Path(__file__).resolve().parent / "runtime"

_ENV_ID = "webharbor.v1"
#: Name segment of the browser sidecar: NOT ``webharbor.v1`` followed by ``-``,
#: so ``naming.match_pattern`` never selects it (see module docstring).
_BROWSER_NAME_SEGMENT = "webharbor.v1_browser"
#: The sidecar's RPC port (``WH_RPC_PORT``), published through the site container.
_CPORT_API = 8000
#: Dedicated host-port band (range_end exclusive); every env declares its band
#: beside its own allocator (``lite/gym/utils/backend/ports.py``).
_API_PORT_RANGE = (26000, 27000)
_IN_CONTAINER_RUNTIME = "/opt/cua-v1"
_CHROMIUM_POLICY = "/etc/chromium/policies/managed/webharbor-v1.json"
#: Where the sidecar writes the run package (``WH_RUN_DIR``) and grading reads it.
_RUN_DIR = "/tmp/wh_run_dir"
_TESTS_DIR = "/tests"
_DOCKER_RUN_TIMEOUT_S = 180.0
_DOCKER_CP_TIMEOUT_S = 120.0
#: Judge settings some verifiers read (``llm_text_match`` & co.); forwarded to the
#: grader by NAME so the key never appears in an argv.
JUDGE_ENV_KEYS = ("OPENAI_API_KEY", "OPENAI_BASE_URL", "JUDGE_MODEL")


@dataclass
class WebHarborV1Container(LiteContainerBase):
    """Site container (``name``) + browser sidecar (``browser_name``) for one episode."""

    name: str
    browser_name: str
    api_port: int
    site_image: str
    browser_image: str
    site_port: int
    site_memory: str = "2g"
    browser_memory: str = "3g"
    boot_timeout: float = 120.0
    _ports_owned: tuple[int, ...] = field(default=(), repr=False)

    rm_label: ClassVar[str] = _ENV_ID

    @property
    def base_url(self) -> str:
        return f"http://localhost:{self.api_port}"

    # ── Lifecycle ─────────────────────────────────────────────────────────────
    def start(self) -> None:
        """Run the site, then the sidecar in its namespaces, then wait for
        ``/healthz``; the docker-create slot is held across the whole boot."""
        from lite.gym.remote.admission import docker_create_slot

        with docker_create_slot():
            self._register()
            try:
                docker_run_detached(
                    name=self.name,
                    image=self.site_image,
                    auto_remove=True,
                    volumes=(f"{RUNTIME_DIR / 'grade.py'}:{_IN_CONTAINER_RUNTIME}/grade.py:ro",),
                    ports=((self.api_port, _CPORT_API),),
                    memory=self.site_memory,
                    timeout=_DOCKER_RUN_TIMEOUT_S,
                    label=f"{_ENV_ID} site",
                )
                docker_run_detached(
                    name=self.browser_name,
                    image=self.browser_image,
                    auto_remove=True,
                    init=True,
                    network=f"container:{self.name}",
                    pid=f"container:{self.name}",
                    entrypoint="bash",
                    command=(f"{_IN_CONTAINER_RUNTIME}/browser_entrypoint.sh",),
                    env={
                        "WH_PORT": str(self.site_port),
                        "WH_RPC_PORT": str(_CPORT_API),
                        "WH_RUN_DIR": _RUN_DIR,
                        # tini is not PID 1 in the shared PID namespace; as a
                        # subreaper it still reaps the sidecar's orphaned Chromium.
                        "TINI_SUBREAPER": "1",
                    },
                    volumes=(
                        f"{RUNTIME_DIR}:{_IN_CONTAINER_RUNTIME}:ro",
                        f"{RUNTIME_DIR / 'chromium_policy.json'}:{_CHROMIUM_POLICY}:ro",
                    ),
                    memory=self.browser_memory,
                    timeout=_DOCKER_RUN_TIMEOUT_S,
                    label=f"{_ENV_ID} browser",
                )
            except RuntimeError as e:
                # ``docker run`` exited non-zero (e.g. the site died before the
                # sidecar joined its namespaces): an infra failure a fresh reset
                # recovers from.
                raise TrueInfraFailure(f"{_ENV_ID} container boot failed: {e}") from e
            self._wait_ready()

    def _wait_ready(self) -> None:
        """Poll the sidecar's ``/healthz`` until the site answers. Still booting
        at the deadline is RECOVERABLE -> ``CapacityExhausted.warming``."""
        url = f"{self.base_url}/healthz"
        deadline = time.monotonic() + self.boot_timeout
        last = "no response"
        while time.monotonic() < deadline:
            try:
                resp = requests.get(url, timeout=(5, 5))
                if resp.status_code == 200 and resp.json().get("ok"):
                    return
                last = f"HTTP {resp.status_code} {resp.text[:80]}"
            except Exception as e:
                last = f"{type(e).__name__}: {str(e)[:80]}"
            time.sleep(1.0)
        raise CapacityExhausted.warming(
            what=f"{_ENV_ID} site/browser in {self.name} not ready in {self.boot_timeout}s "
            f"(last: {last})",
        )

    def _pre_destroy(self) -> None:
        # The sidecar lives in the site container's namespaces; remove it first.
        docker_rm_f(self.browser_name, timeout=self.rm_timeout_s, label=self.rm_label)

    # ── Grading ───────────────────────────────────────────────────────────────
    def grade(
        self,
        *,
        tests_tar: bytes,
        site: str,
        db_name: str,
        verify_module: str,
        timeout_s: float,
        judge_env: dict[str, str],
        task: str,
    ) -> dict[str, Any]:
        """Move the finalized run dir from the sidecar into the site container,
        unpack the task's ``tests/`` tar at ``/tests``, run ``grade.py`` and return
        its result. Raises :class:`WebHarborVerifierError` when there is no verdict."""
        try:
            _docker_cp_stream(f"{self.browser_name}:{_RUN_DIR}", f"{self.name}:/tmp/")
            _run(["docker", "cp", "-", f"{self.name}:/"], _DOCKER_CP_TIMEOUT_S, stdin=tests_tar)
            argv = ["docker", "exec"]
            for key in judge_env:
                argv += ["-e", key]
            argv += [
                self.name,
                "python3",
                f"{_IN_CONTAINER_RUNTIME}/grade.py",
                "--run-dir",
                _RUN_DIR,
                "--tests-dir",
                _TESTS_DIR,
                "--site",
                site,
                "--db-name",
                db_name,
                "--verify-module",
                verify_module,
                "--timeout",
                str(timeout_s),
            ]
            out = _run(argv, timeout_s + 60.0, env={**os.environ, **judge_env})
            # Split on "\n" only: str.splitlines() would also split on
            # U+2028/U+2029/U+0085, which ensure_ascii=False leaves raw inside
            # evidence text — the last "line" would be a fragment and the
            # sample would be dropped. The \n split keeps tolerating noise
            # lines before the grader's single JSON line.
            result = json.loads(out.strip().split("\n")[-1])
        except subprocess.TimeoutExpired as e:
            raise WebHarborVerifierError(
                f"{_ENV_ID} grading timed out in {self.name}",
                kind="timeout",
                task=task,
            ) from e
        except (RuntimeError, ValueError) as e:
            raise WebHarborVerifierError(
                f"{_ENV_ID} grading failed in {self.name}: {e}",
                kind="grader_failed",
                task=task,
            ) from e
        error = result.get("error")
        if error == "timeout":
            raise WebHarborVerifierError(
                f"{_ENV_ID} verifier {verify_module} timed out after {timeout_s:.0f}s",
                kind="timeout",
                task=task,
            )
        if error is not None:
            kind = "no_verdict" if error == "no_verdict" else "grader_failed"
            raise WebHarborVerifierError(
                f"{_ENV_ID} verifier {verify_module} gave no verdict ({error}): "
                f"{str(result.get('stderr_tail', ''))[-500:]}",
                kind=kind,
                task=task,
            )
        return result


def _run(
    argv: list[str],
    timeout: float,
    env: dict[str, str] | None = None,
    stdin: bytes | None = None,
) -> str:
    r = subprocess.run(argv, capture_output=True, timeout=timeout, env=env, input=stdin)
    if r.returncode != 0:
        stderr = r.stderr.decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"{' '.join(argv[:3])} failed (exit {r.returncode}): {stderr[:500]}")
    return r.stdout.decode("utf-8", errors="replace")


def _docker_cp_stream(src: str, dst: str) -> None:
    """``docker cp SRC - | docker cp - DST``: container to container, no host copy.
    Each side gets ``_DOCKER_CP_TIMEOUT_S``; a timeout kills both and re-raises."""
    reader = subprocess.Popen(
        ["docker", "cp", src, "-"], stdout=subprocess.PIPE, stderr=subprocess.PIPE
    )
    writer = subprocess.Popen(
        ["docker", "cp", "-", dst],
        stdin=reader.stdout,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    assert reader.stdout is not None
    reader.stdout.close()  # the writer's copy remains: a writer that exits SIGPIPEs the reader
    try:
        _, writer_err = writer.communicate(timeout=_DOCKER_CP_TIMEOUT_S)
        _, reader_err = reader.communicate(timeout=_DOCKER_CP_TIMEOUT_S)
    except subprocess.TimeoutExpired:
        for proc in (writer, reader):
            proc.kill()
            proc.communicate()
        raise
    if reader.returncode != 0 or writer.returncode != 0:
        detail = (reader_err or writer_err).decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"docker cp {src} -> {dst} failed: {detail[:500]}")


# ── Factory ───────────────────────────────────────────────────────────────────
@dataclass
class WebHarborV1ContainerFactory:
    """Reserves the host port + assigns both names from the ``env.identity`` scope
    + pre-reaps same-named zombies (``build()``, fast/sync); ``start()`` boots.
    One ``build()`` + ``start()`` per episode (non-poolable)."""

    site_image: str
    browser_image: str
    site_port: int
    site_memory: str = "2g"
    browser_memory: str = "3g"
    boot_timeout: float = 120.0
    # scope, threaded from env.identity (server mode) or all-None (direct mode)
    session_id: str | None = None
    token_hash: str | None = None
    server_port: int | None = None
    task_id: str | None = None

    def _make_name(self, env_segment: str, suffix: str) -> str:
        identity = EnvIdentity(
            session_id=self.session_id,
            token_hash=self.token_hash,
            server_port=self.server_port,
        )
        return format_container_name(
            env_id=env_segment,
            task_id=self.task_id,
            suffix=suffix,
            session_id=identity.resolved_session_id(),
            token_hash=identity.token_hash,
            server_port=identity.server_port,
        ).lower()

    def build(self) -> WebHarborV1Container:
        (api_port,) = allocate_ports(
            n=1, range_start=_API_PORT_RANGE[0], range_end=_API_PORT_RANGE[1]
        )
        suffix = uuid.uuid4().hex[:6]
        name = self._make_name(_ENV_ID, suffix)
        browser_name = self._make_name(_BROWSER_NAME_SEGMENT, suffix)
        for stale in (browser_name, name):
            try:
                subprocess.run(_rm_argv(stale), capture_output=True, timeout=60)
            except Exception:
                pass  # best-effort pre-reap (names are uuid-unique); never leak the reserved port
        return WebHarborV1Container(
            name=name,
            browser_name=browser_name,
            api_port=api_port,
            site_image=self.site_image,
            browser_image=self.browser_image,
            site_port=self.site_port,
            site_memory=self.site_memory,
            browser_memory=self.browser_memory,
            boot_timeout=self.boot_timeout,
            _ports_owned=(api_port,),
        )
