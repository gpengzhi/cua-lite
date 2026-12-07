"""webarena_verified per-episode site containers: a fresh official image per writable site.

The four sites tasks write to (shopping, shopping_admin, reddit, gitlab) keep all their
state -- databases, uploads, search index -- in the image layer, not in a volume, so a
container started from the image IS the seed state. Each episode gets its own container
per writable site of its task, removed when the episode closes, so one episode's writes
never reach another and every task starts from the state the grader expects. The map and
wikipedia sites have no write tasks and stay shared (``scripts/install.sh``).

A site container publishes the site on one host port from this env's band, on 127.0.0.1
only (the images accept auto-login headers), and is told that URL through
``WA_ENV_CTRL_EXTERNAL_SITE_URL``: the image's own init rewrites the site's base URL to it.
Every site container of an episode matches the reaper's ``-webarena_verified-`` pattern;
``main.py`` reports the first as the episode's ``external_resource_id`` and keeps the rest
in use through ``WebArenaVerifiedServices.reap``.

Run: not directly. Imported by ``lite/gym/envs/webarena_verified/main.py``.
"""

from __future__ import annotations

import subprocess
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import ClassVar

import requests

from lite.gym.container import LiteContainerBase
from lite.gym.errors import CapacityExhausted, EnvDepsMissingError, TrueInfraFailure
from lite.gym.utils.backend.docker import docker_run_detached
from lite.gym.utils.backend.ports import allocate_ports
from lite.gym.utils.config.identity import EnvIdentity
from lite.gym.utils.config.naming import format_container_name

_ENV_ID = "webarena_verified"
#: Dedicated host-port band (range_end exclusive); every env declares its band
#: beside its own allocator (``lite/gym/utils/backend/ports.py``).
_PORT_RANGE = (27000, 28000)
_HOST_IP = "127.0.0.1"
_DOCKER_RUN_TIMEOUT_S = 180.0
#: Readiness polling cadence for the container's docker state, so a crashed
#: container fails in seconds rather than after the whole boot timeout.
_CONTAINER_CHECK_INTERVAL_S = 5.0
_README = "lite/gym/envs/webarena_verified/README.md"


@dataclass(frozen=True)
class SiteImage:
    """How one writable site's official image is run and probed."""

    image: str
    #: Port the site listens on inside the container; ``None`` = the published host
    #: port itself (GitLab's nginx listens on its external URL's port).
    container_port: int | None
    #: Page that answers 200 once the site serves; redirects are not followed.
    ready_path: str


#: The sites that get a container per episode. ``scripts/install.sh load`` pulls or
#: loads these images; it runs containers only for the shared map and wikipedia.
SITE_IMAGES: dict[str, SiteImage] = {
    "shopping": SiteImage(
        "am1n3e/webarena-verified-shopping:latest", 80, "/customer/account/login"
    ),
    "shopping_admin": SiteImage("am1n3e/webarena-verified-shopping_admin:latest", 80, "/admin"),
    "reddit": SiteImage("am1n3e/webarena-verified-reddit:latest", 80, "/"),
    "gitlab": SiteImage("am1n3e/webarena-verified-gitlab:latest", None, "/users/sign_in"),
}


@dataclass
class WebArenaSiteContainer(LiteContainerBase):
    """One writable site for one episode, published on ``base_url``."""

    name: str
    site: str
    api_port: int
    boot_timeout: float
    _ports_owned: tuple[int, ...] = field(default=(), repr=False)

    rm_label: ClassVar[str] = _ENV_ID

    @property
    def base_url(self) -> str:
        """The site's origin on this host, as the browser and the grader see it."""
        return f"http://localhost:{self.api_port}"

    def start(
        self,
        *,
        acquire_slot: bool = True,
        on_started: Callable[[], None] | None = None,
    ) -> None:
        """``docker run`` the site's image, then wait for its ready page.

        ``acquire_slot=False`` is for a multi-site episode whose boot holds ONE
        ``docker_create_slot`` across every site: a slot wait then cannot fail
        after an earlier site is already up (the boot removes what it started).

        ``on_started`` runs after ``docker run`` returns -- the container exists
        but may still be warming. It lets the episode publish the name to the
        drift reaper for the whole readiness wait, without exposing a name before
        the container exists (which the ghost check would classify as gone).
        """
        from lite.gym.remote.admission import docker_create_slot

        spec = SITE_IMAGES[self.site]
        if acquire_slot:
            with docker_create_slot():
                self._start_locked(spec, on_started)
        else:
            self._start_locked(spec, on_started)

    def _start_locked(
        self, spec: SiteImage, on_started: Callable[[], None] | None
    ) -> None:
        """Boot one container; the caller holds the docker-create slot (if any)."""
        self._register()
        try:
            docker_run_detached(
                name=self.name,
                image=spec.image,
                ports=((self.api_port, spec.container_port or self.api_port),),
                host_ip=_HOST_IP,
                env={"WA_ENV_CTRL_EXTERNAL_SITE_URL": self.base_url},
                timeout=_DOCKER_RUN_TIMEOUT_S,
                label=f"{_ENV_ID} {self.site}",
            )
        except FileNotFoundError as e:
            raise EnvDepsMissingError(
                what=f"docker CLI not found while booting {_ENV_ID} {self.site}",
                install="install the docker CLI and ensure this host can run containers",
                see=_README,
            ) from e
        except RuntimeError as e:
            raise TrueInfraFailure(f"{_ENV_ID} {self.site} container boot failed: {e}") from e
        except OSError as e:
            raise TrueInfraFailure(f"{_ENV_ID} {self.site} docker run failed: {e}") from e
        if on_started is not None:
            on_started()
        self._wait_ready(spec.ready_path)

    def _wait_ready(self, ready_path: str) -> None:
        """Poll the ready page until it answers 200.

        Still booting at the deadline is RECOVERABLE -> ``CapacityExhausted.warming``;
        a container that exited is terminal for this attempt -> ``TrueInfraFailure``
        with its log tail, so a crash does not burn the whole boot timeout.
        """
        url = self.base_url + ready_path
        deadline = time.monotonic() + self.boot_timeout
        last = "no response"
        next_state_check = time.monotonic()
        # A session of its own: every site is on localhost and cookies ignore the
        # port, so a shared jar would hand one container's cookies to another.
        # No proxy from the environment: http_proxy would never reach localhost.
        with requests.Session() as probe:
            probe.trust_env = False
            while time.monotonic() < deadline:
                if time.monotonic() >= next_state_check:
                    status = self._container_status()
                    if status in ("exited", "dead", "missing"):
                        tail = self._container_log_tail()
                        raise TrueInfraFailure(
                            f"{_ENV_ID} {self.site} container {self.name} is {status} "
                            f"before its ready page answered (last: {last})"
                            + (f"; docker logs: {tail}" if tail else "")
                        )
                    next_state_check = time.monotonic() + _CONTAINER_CHECK_INTERVAL_S
                try:
                    resp = probe.get(url, timeout=(5, 10), allow_redirects=False)
                    if resp.status_code == 200:
                        return
                    last = f"HTTP {resp.status_code}"
                except requests.RequestException as e:
                    last = f"{type(e).__name__}: {str(e)[:80]}"
                time.sleep(1.0)
        raise CapacityExhausted.warming(
            what=f"{_ENV_ID} {self.site} in {self.name} not ready in {self.boot_timeout:.0f}s "
            f"(last: {last})",
        )

    def _container_status(self) -> str | None:
        """The container's docker state; ``None`` when it cannot be probed."""
        try:
            r = subprocess.run(
                ["docker", "container", "inspect", "-f", "{{.State.Status}}", self.name],
                capture_output=True, text=True, errors="replace", timeout=10,
            )
        except (OSError, subprocess.SubprocessError):
            return None
        if r.returncode != 0:
            return "missing"
        return (r.stdout or "").strip() or None

    def _container_log_tail(self, lines: int = 20) -> str:
        """Last container log lines, best effort (empty when docker cannot read them)."""
        try:
            r = subprocess.run(
                ["docker", "logs", "--tail", str(lines), self.name],
                capture_output=True, text=True, errors="replace", timeout=10,
            )
        except (OSError, subprocess.SubprocessError):
            return ""
        return ((r.stdout or "") + (r.stderr or "")).strip()[-1000:]


def new_site_container(
    site: str, *, task_id: str, identity: EnvIdentity, boot_timeout: float
) -> WebArenaSiteContainer:
    """Reserve a host port and name an unstarted container for ``site``; ``start()`` boots it."""
    (port,) = allocate_ports(n=1, range_start=_PORT_RANGE[0], range_end=_PORT_RANGE[1])
    name = format_container_name(
        env_id=_ENV_ID,
        task_id=task_id,
        suffix=f"{site}-{uuid.uuid4().hex[:6]}",
        session_id=identity.resolved_session_id(),
        token_hash=identity.token_hash,
        server_port=identity.server_port,
    )
    return WebArenaSiteContainer(
        name=name, site=site, api_port=port, boot_timeout=boot_timeout, _ports_owned=(port,)
    )


def image_present(image: str) -> bool:
    """True when ``image`` is in the local docker store (``docker run`` would pull it).

    A missing docker CLI is a terminal deps error; a hung daemon is a recoverable
    warming condition, not a bare ``FileNotFoundError``/``TimeoutExpired``.
    """
    try:
        r = subprocess.run(["docker", "image", "inspect", image], capture_output=True, timeout=30)
    except subprocess.TimeoutExpired as e:
        raise CapacityExhausted.warming(
            what=f"docker image inspect {image} timed out after 30s",
        ) from e
    except FileNotFoundError as e:
        raise EnvDepsMissingError(
            what="docker CLI not found (needed for the per-episode site images)",
            install="install the docker CLI and ensure this host can run containers",
            see=_README,
        ) from e
    except OSError as e:
        raise EnvDepsMissingError(
            what=f"docker is not usable while checking site image {image}: {e}",
            install="fix this host's docker access (CLI, daemon socket, permissions)",
            see=_README,
        ) from e
    return r.returncode == 0
