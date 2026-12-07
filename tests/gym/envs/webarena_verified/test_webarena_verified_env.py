"""Offline tests for the webarena_verified env: reset, terminate, grading, cleanup, health.

No browser, no sites and no docker: ``playwright.async_api`` is a fake whose pages
return a fixed frame and page text, the per-episode site containers are fakes on ports
27000+, the catalog holds one task, and the official grader is a stub script that
scores a response with ``status == "SUCCESS"`` as 1.0. Unlike
``test_webarena_verified_step.py`` these run without a built ``.cache/`` catalog.
"""

from __future__ import annotations

import contextlib
import copy
import importlib
import io
import json
import sys
import types
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
import yaml
from PIL import Image

from lite.core.messages.final import make_no_tool_call_final_actions
from lite.core.tools.calls import make_tool_call
from lite.gym.envs.webarena_verified import page as page_module
from lite.gym.errors import CapacityExhausted, EnvDepsMissingError, EnvUnavailable

_MAIN = "lite.gym.envs.webarena_verified.main"
_SITE = "http://localhost:8772"


class _FakePlaywrightError(Exception):
    """Stand-in for ``playwright.async_api.Error`` (playwright is faked here)."""
_TASK = {
    "task_id": 7,
    "intent_template_id": 1,
    "sites": ["shopping"],
    "intent": "Find the cheapest candle",
    "start_urls": [f"{_SITE}/"],
    "instruction": f"## Task Input\nFind the cheapest candle.\nStart URLs: {_SITE}/",
    "mutating": False,
}
_SITE_CONFIG = {
    "environments": {
        "__SHOPPING__": {
            "urls": [_SITE],
            "use_header_login": True,
            "credentials": {"username": "emma", "password": "pw"},
        },
        "__REDDIT__": {
            "urls": ["http://localhost:11000"],
            "use_header_login": True,
            "credentials": {"username": "marvel", "password": "pw"},
        },
        "__GITLAB__": {
            "urls": ["http://localhost:18023"],
            "credentials": {"username": "root", "password": "pw"},
        },
        "__MAP__": {"urls": ["http://localhost:3030"]},
    }
}
_ANSWER = (
    '{"task_type": "RETRIEVE", "status": "SUCCESS", "retrieved_data": ["Candle"], '
    '"error_details": null}'
)

# Stands in for `webarena-verified eval-tasks --task-ids N --output-dir D --config C`.
_GRADER = """\
import json, os, sys, time
from pathlib import Path
if os.environ.get("FAKE_GRADER_FAIL"):
    sys.exit("grader crashed")
args = dict(zip(sys.argv[2::2], sys.argv[3::2]))
if os.environ.get("FAKE_GRADER_HANG"):
    print("grading task", args["--task-ids"], flush=True)
    time.sleep(60)
task_dir = Path(args["--output-dir"]) / args["--task-ids"]
ok = json.loads((task_dir / "agent_response.json").read_text()).get("status") == "SUCCESS"
config = json.loads(Path(args["--config"]).read_text())
result = {"status": "SUCCESS" if ok else "FAILURE", "score": float(ok),
          "shopping_urls": config["environments"]["__SHOPPING__"]["urls"]}
(task_dir / "eval_result.json").write_text(json.dumps(result))
"""


def _png() -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (8, 8), "white").save(buf, format="PNG")
    return buf.getvalue()


class _FakeSite:
    """Stands in for ``container.WebArenaSiteContainer``."""

    fail_start: set[str] = set()

    def __init__(self, site: str, port: int):
        self.site = site
        self.name = f"lite-env-local-webarena_verified-7-{site}-{port}"
        self.base_url = f"http://localhost:{port}"
        self.started = self.destroyed = False
        self.acquire_slot: bool | None = None

    def start(self, *, acquire_slot: bool = True, on_started=None) -> None:
        self.acquire_slot = acquire_slot
        if self.site in self.fail_start:
            raise RuntimeError(f"{self.site} boot failed")
        self.started = True
        if on_started is not None:
            on_started()

    def destroy(self) -> None:
        self.destroyed = True


@pytest.fixture()
def booted() -> list[_FakeSite]:
    """The fake site containers the env created, in order."""
    return []


@pytest.fixture()
def wav(monkeypatch, tmp_path, booted):
    """``main`` imported against a one-task catalog, the stub grader and fake site
    containers, in an isolated registry."""
    from lite.gym.utils import config as env_config

    registry_mod = importlib.import_module("lite.gym.registry")
    for name in ("_env_make_kwargs", "_env_supported_kwargs", "_families", "_import_locks",
                 "_imported", "_imported_remote_urls", "_services", "_specs", "_splits"):
        monkeypatch.setattr(registry_mod, name, {})
    for name in ("_declared_env_ids", "_services_started", "_tasks_registered"):
        monkeypatch.setattr(registry_mod, name, set())
    monkeypatch.delenv("CUA_LITE_ENV_SERVER_URL", raising=False)
    # Importing main below also binds it on the package; undo that with the rest.
    package = importlib.import_module("lite.gym.envs.webarena_verified")
    monkeypatch.setattr(package, "main", getattr(package, "main", None), raising=False)

    grader = tmp_path / "webarena-verified"
    grader.write_text(f"#!{sys.executable}\n{_GRADER}")
    grader.chmod(0o755)
    (tmp_path / "tasks.json").write_text(json.dumps([_TASK]))
    (tmp_path / "site_config.json").write_text(json.dumps(_SITE_CONFIG))
    default = Path(page_module.__file__).parent / "configs" / "default.yaml"
    config = yaml.safe_load(default.read_text())
    config["env_kwargs"]["post_action_delay"] = 0.0
    monkeypatch.setenv("HOME", str(tmp_path))
    config["server_kwargs"].update(
        tasks_file=str(tmp_path / "tasks.json"),
        site_config_file=str(tmp_path / "site_config.json"),
        grader_bin="~/webarena-verified",  # as the health() install hint suggests
    )
    (tmp_path / "config.yaml").write_text(yaml.safe_dump(config))
    monkeypatch.setenv("WEBARENA_VERIFIED_CONFIG", str(tmp_path / "config.yaml"))
    monkeypatch.delitem(sys.modules, _MAIN, raising=False)
    env_config.load.cache_clear()
    module = importlib.import_module(_MAIN)

    def new_site_container(site, *, task_id, identity, boot_timeout):
        booted.append(_FakeSite(site, 27000 + len(booted)))
        return booted[-1]

    monkeypatch.setattr(module, "new_site_container", new_site_container)
    monkeypatch.setattr(module, "image_present", lambda image: True)
    monkeypatch.setattr(module, "docker_create_slot", contextlib.nullcontext)
    monkeypatch.setattr(_FakeSite, "fail_start", set())
    yield module
    sys.modules.pop(_MAIN, None)
    env_config.load.cache_clear()


@pytest.fixture()
def browser(monkeypatch):
    """A fake ``playwright.async_api``; every new page shows the shopping home page."""
    context = MagicMock(pages=[])

    async def new_page():
        page = MagicMock(url=f"{_SITE}/")
        # Playwright's goto answers Response | None; the fake serves None.
        page.goto = AsyncMock(return_value=None)
        page.title = AsyncMock(return_value="One Stop Market")
        page.screenshot = AsyncMock(return_value=_png())
        page.evaluate = AsyncMock(
            side_effect=lambda script: [] if "querySelectorAll" in script else "Welcome"
        )
        page.wait_for_timeout = AsyncMock()
        page.bring_to_front = AsyncMock()
        page.is_closed = MagicMock(return_value=False)
        context.pages.append(page)
        return page

    context.new_page = AsyncMock(side_effect=new_page)
    context.add_init_script = AsyncMock()
    context.close = AsyncMock()
    chromium = MagicMock(new_context=AsyncMock(return_value=context), close=AsyncMock())
    playwright = MagicMock(stop=AsyncMock())
    playwright.chromium.launch = AsyncMock(return_value=chromium)
    api = types.ModuleType("playwright.async_api")
    api.async_playwright = lambda: MagicMock(start=AsyncMock(return_value=playwright))
    api.Error = _FakePlaywrightError
    monkeypatch.setitem(sys.modules, "playwright", types.ModuleType("playwright"))
    monkeypatch.setitem(sys.modules, "playwright.async_api", api)
    return SimpleNamespace(playwright=playwright, chromium=chromium, context=context)


def _response(env) -> dict:
    return json.loads((env.task_dir / "agent_response.json").read_text())


@pytest.mark.asyncio
async def test_reset_resolves_only_site_hosts_records_the_har_and_logs_in(
    wav, browser, booted, tmp_path
):
    env = wav.LocalWebArenaVerifiedEnv(
        task=_TASK, cursor=False, extra_tools=["response"], trajectory_dir=str(tmp_path / "runs")
    )
    obs = await env.reset()

    launch_args = browser.playwright.chromium.launch.await_args.kwargs["args"]
    assert "--host-resolver-rules=MAP * ~NOTFOUND, EXCLUDE localhost" in launch_args
    context_kwargs = browser.chromium.new_context.await_args.kwargs
    assert context_kwargs["record_har_path"] == str(env.task_dir / "network.har")
    assert context_kwargs["extra_http_headers"] == {"X-M2-Customer-Auto-Login": "emma:pw"}
    browser.context.pages[0].goto.assert_awaited_once()
    assert obs.text.startswith("## Task Input\nFind the cheapest candle.") and obs.image
    await env.close()


@pytest.mark.asyncio
async def test_reset_boots_the_task_sites_and_rebases_its_urls_onto_them(
    wav, browser, booted, tmp_path
):
    env = wav.LocalWebArenaVerifiedEnv(
        task=_TASK, cursor=False, extra_tools=["response"], trajectory_dir=str(tmp_path / "runs")
    )
    obs = await env.reset()

    (shopping,) = booted
    assert shopping.site == "shopping" and shopping.started
    assert env.external_resource_id == shopping.name
    # The prompt, the start tab and the episode's site config name the episode's
    # container; the shared sites keep their configured URLs.
    assert "Start URLs: http://localhost:27000/" in obs.text and _SITE not in obs.text
    browser.context.pages[0].goto.assert_awaited_once()
    assert browser.context.pages[0].goto.await_args.args[0] == "http://localhost:27000/"
    episode_config = json.loads((env._episode_root / "site_config.json").read_text())
    environments = episode_config["environments"]
    assert environments["__SHOPPING__"]["urls"] == ["http://localhost:27000"]
    assert environments["__REDDIT__"]["urls"] == ["http://localhost:11000"]
    assert environments["__MAP__"]["urls"] == ["http://localhost:3030"]
    await env.close()


@pytest.mark.asyncio
async def test_a_two_site_task_keeps_both_containers_in_use(wav, browser, booted, tmp_path):
    task = {**_TASK, "sites": ["reddit", "shopping", "map"]}
    env = wav.LocalWebArenaVerifiedEnv(task=task, cursor=False, extra_tools=["response"])
    await env.reset()

    reddit, shopping = booted  # map stays shared: no container
    assert env.external_resource_id == reddit.name
    assert wav._EPISODE_CONTAINERS == {reddit.name: (reddit.name, shopping.name)}
    reaped = {}
    services = wav.WebArenaVerifiedServices()
    services._reaper = SimpleNamespace(
        reap=lambda env_id, scope, in_use, boot: reaped.setdefault("in_use", in_use) and 0
    )
    services.reap("webarena_verified", SimpleNamespace(server_port=30200), {reddit.name})
    assert reaped["in_use"] == {reddit.name, shopping.name}

    await env.close()
    assert reddit.destroyed and shopping.destroyed
    assert env.external_resource_id is None and wav._EPISODE_CONTAINERS == {}


@pytest.mark.asyncio
async def test_a_failed_boot_removes_what_it_started(wav, browser, booted, monkeypatch):
    monkeypatch.setattr(_FakeSite, "fail_start", {"shopping"})
    task = {**_TASK, "sites": ["reddit", "shopping"]}
    env = wav.LocalWebArenaVerifiedEnv(task=task, cursor=False, extra_tools=["response"])
    with pytest.raises(RuntimeError, match="shopping boot failed"):
        await env.reset()
    assert [c.destroyed for c in booted] == [True, True]
    assert env.external_resource_id is None and wav._EPISODE_CONTAINERS == {}
    browser.playwright.chromium.launch.assert_not_awaited()


@pytest.mark.asyncio
async def test_reset_without_a_site_image_fails_before_booting(wav, browser, booted, monkeypatch):
    monkeypatch.setattr(wav, "image_present", lambda image: False)
    env = wav.LocalWebArenaVerifiedEnv(task=_TASK, cursor=False, extra_tools=["response"])
    with pytest.raises(EnvDepsMissingError, match="install.sh load shopping"):
        await env.reset()
    assert booted == []


def _resp(status: int) -> SimpleNamespace:
    return SimpleNamespace(status=status)


async def _fake_new_page(browser, goto):
    """A new fake context page whose ``goto`` answers with the ``goto`` mock.

    The pages append to the fixture's shared ``context.pages`` list, as the
    fixture's own ``new_page`` does.
    """
    page = MagicMock(url=f"{_SITE}/")
    page.goto = goto
    page.screenshot = AsyncMock(return_value=_png())
    page.evaluate = AsyncMock(
        side_effect=lambda script: [] if "querySelectorAll" in script else "Welcome"
    )
    page.wait_for_timeout = AsyncMock()
    page.bring_to_front = AsyncMock()
    page.is_closed = MagicMock(return_value=False)
    browser.context.pages.append(page)
    return page


def _serve_5xx_then_recover(browser, statuses):
    """``context.new_page`` answers ``goto`` with ``statuses``, then serves.

    A ``goto`` that answers 5xx is retried by ``_goto_until_serving``; the
    trailing ``None`` (no response object, as the fixture's default) serves.
    """
    async def new_page():
        goto = AsyncMock(side_effect=[_resp(s) for s in statuses] + [None])
        return await _fake_new_page(browser, goto)

    browser.context.new_page = AsyncMock(side_effect=new_page)


@pytest.mark.asyncio
async def test_reset_retries_a_5xx_start_url_until_it_serves(
    wav, browser, booted, monkeypatch, tmp_path
):
    """A just-booted container can answer 5xx on pages other than its ready page
    (gitlab: "GitLab is not responding (502)") — the episode must not start on
    the first answer, but on the first served page."""
    monkeypatch.setattr(wav, "_START_URL_5XX_RETRY_S", 30.0)
    monkeypatch.setattr(wav, "_START_URL_5XX_BACKOFF_S", (0.0, 0.0))
    _serve_5xx_then_recover(browser, [502, 503])

    env = wav.LocalWebArenaVerifiedEnv(
        task=_TASK, cursor=False, extra_tools=["response"], trajectory_dir=str(tmp_path / "runs")
    )
    obs = await env.reset()

    page = browser.context.pages[0]
    assert page.goto.await_count == 3
    assert [c.args[0] for c in page.goto.await_args_list] == ["http://localhost:27000/"] * 3
    assert obs.text.startswith("## Task Input") and obs.image
    await env.close()


@pytest.mark.asyncio
async def test_reset_retries_a_navigation_error_until_it_serves(
    wav, browser, booted, monkeypatch, tmp_path
):
    """A container that restarts its services during boot can refuse the
    connection or time the navigation out; that is retried like a 5xx answer."""
    monkeypatch.setattr(wav, "_START_URL_5XX_RETRY_S", 30.0)
    monkeypatch.setattr(wav, "_START_URL_5XX_BACKOFF_S", (0.0, 0.0))

    async def new_page():
        goto = AsyncMock(
            side_effect=[_FakePlaywrightError("net::ERR_CONNECTION_REFUSED"), None]
        )
        return await _fake_new_page(browser, goto)

    browser.context.new_page = AsyncMock(side_effect=new_page)

    env = wav.LocalWebArenaVerifiedEnv(
        task=_TASK, cursor=False, extra_tools=["response"], trajectory_dir=str(tmp_path / "runs")
    )
    obs = await env.reset()

    page = browser.context.pages[0]
    assert page.goto.await_count == 2
    assert obs.text.startswith("## Task Input") and obs.image
    await env.close()


@pytest.mark.asyncio
async def test_reset_raises_capacity_exhausted_when_a_start_url_stays_5xx(
    wav, browser, booted, monkeypatch
):
    """A site still serving 5xx past the retry window is a bad boot: the episode
    is retried on a fresh one instead of being scored against a dead site."""
    monkeypatch.setattr(wav, "_START_URL_5XX_RETRY_S", 0.05)
    monkeypatch.setattr(wav, "_START_URL_5XX_BACKOFF_S", (0.01, 0.01))

    async def new_page():
        return await _fake_new_page(browser, AsyncMock(return_value=_resp(502)))

    browser.context.new_page = AsyncMock(side_effect=new_page)

    env = wav.LocalWebArenaVerifiedEnv(task=_TASK, cursor=False, extra_tools=["response"])
    with pytest.raises(CapacityExhausted, match="last: HTTP 502"):
        await env.reset()
    assert [c.destroyed for c in booted] == [True]
    assert env.external_resource_id is None and wav._EPISODE_CONTAINERS == {}


@pytest.mark.asyncio
async def test_gitlab_login_page_is_retried_on_5xx(
    wav, browser, booted, monkeypatch, tmp_path
):
    """The gitlab form login runs right after boot too: a 502 sign-in page is
    retried (a plain goto would leave the episode without a session)."""
    monkeypatch.setattr(wav, "_START_URL_5XX_RETRY_S", 30.0)
    monkeypatch.setattr(wav, "_START_URL_5XX_BACKOFF_S", (0.0, 0.0))
    task = {
        **_TASK,
        "sites": ["gitlab"],
        "start_urls": ["http://localhost:18023/"],
        "instruction": "## Task Input\nFind the cheapest candle.\nStart URLs: http://localhost:18023/",
    }

    async def new_page():
        # The first page the login's throwaway context opens retries its 502
        # sign-in; the episode's own start page answers normally (None).
        if not browser.context.pages:
            goto = AsyncMock(side_effect=[_resp(502), _resp(200)])
        else:
            goto = AsyncMock(return_value=None)
        p = await _fake_new_page(browser, goto)
        p.get_by_label = MagicMock(return_value=SimpleNamespace(fill=AsyncMock()))
        p.get_by_role = MagicMock(return_value=SimpleNamespace(click=AsyncMock()))
        p.wait_for_load_state = AsyncMock()
        return p

    browser.context.new_page = AsyncMock(side_effect=new_page)
    browser.context.storage_state = AsyncMock(return_value={"cookies": [], "origins": []})

    env = wav.LocalWebArenaVerifiedEnv(
        task=task, cursor=False, extra_tools=["response"], trajectory_dir=str(tmp_path / "runs")
    )
    obs = await env.reset()

    login_page = browser.context.pages[0]
    assert login_page.goto.await_count == 2
    assert login_page.goto.await_args_list[0].args[0].endswith("/users/sign_in")
    assert obs.text.startswith("## Task Input") and obs.image
    await env.close()


@pytest.mark.asyncio
async def test_gitlab_login_retries_when_the_sign_in_post_stays_on_the_form(
    wav, browser, booted, monkeypatch, tmp_path
):
    """A failed/5xx sign-in POST leaves the page on /users/sign_in; the whole
    login is retried inside the window so the episode actually gets a session."""
    monkeypatch.setattr(wav, "_START_URL_5XX_RETRY_S", 30.0)
    monkeypatch.setattr(wav, "_START_URL_5XX_BACKOFF_S", (0.0, 0.0))
    monkeypatch.setattr(wav, "_LOGIN_URL_SETTLE_S", 0.0)
    task = {
        **_TASK,
        "sites": ["gitlab"],
        "start_urls": ["http://localhost:18023/"],
        "instruction": "## Task Input\nFind the cheapest candle.\nStart URLs: http://localhost:18023/",
    }
    attempts = {"n": 0}

    async def login_page(target: str):
        page = await _fake_new_page(browser, AsyncMock(return_value=None))
        page.url = "http://localhost:27000/users/sign_in"

        async def click():
            page.url = target

        page.get_by_label = MagicMock(return_value=SimpleNamespace(fill=AsyncMock()))
        page.get_by_role = MagicMock(
            return_value=SimpleNamespace(click=AsyncMock(side_effect=click))
        )
        page.wait_for_load_state = AsyncMock()
        return page

    async def new_page():
        if attempts["n"] == 0:
            attempts["n"] += 1
            return await login_page("http://localhost:27000/users/sign_in")
        if attempts["n"] == 1:
            attempts["n"] += 1
            return await login_page("http://localhost:27000/")
        return await _fake_new_page(browser, AsyncMock(return_value=None))

    browser.context.new_page = AsyncMock(side_effect=new_page)
    browser.context.storage_state = AsyncMock(return_value={"cookies": [], "origins": []})

    env = wav.LocalWebArenaVerifiedEnv(
        task=task, cursor=False, extra_tools=["response"], trajectory_dir=str(tmp_path / "runs")
    )
    obs = await env.reset()

    # two login attempts (the first stays on the form) + the episode start page.
    assert len(browser.context.pages) == 3
    assert browser.context.storage_state.await_count == 1
    assert obs.text.startswith("## Task Input") and obs.image
    await env.close()


@pytest.mark.asyncio
async def test_a_failing_login_context_close_does_not_mask_the_bad_boot(
    wav, browser, booted, monkeypatch
):
    """A login attempt's throwaway context can raise from close() when its page
    is wedged; that must not replace the attempt's own outcome -- here the
    bad-boot CapacityExhausted that retries the episode on a fresh container."""
    monkeypatch.setattr(wav, "_START_URL_5XX_RETRY_S", 0.05)
    monkeypatch.setattr(wav, "_START_URL_5XX_BACKOFF_S", (0.01, 0.01))
    task = {
        **_TASK,
        "sites": ["gitlab"],
        "start_urls": ["http://localhost:18023/"],
        "instruction": "## Task Input\nFind the cheapest candle.\nStart URLs: http://localhost:18023/",
    }

    async def new_page():
        return await _fake_new_page(browser, AsyncMock(return_value=_resp(502)))

    browser.context.new_page = AsyncMock(side_effect=new_page)
    browser.context.close = AsyncMock(side_effect=_FakePlaywrightError("target closed"))

    env = wav.LocalWebArenaVerifiedEnv(task=task, cursor=False, extra_tools=["response"])
    with pytest.raises(CapacityExhausted, match="gitlab login page"):
        await env.reset()
    assert [c.destroyed for c in booted] == [True]
    assert env.external_resource_id is None and wav._EPISODE_CONTAINERS == {}


def test_rebase_never_matches_a_port_as_the_head_of_a_longer_one(wav):
    origins = {"http://localhost:8772": "http://localhost:27001"}
    text = "http://localhost:8772/a http://localhost:87720/b http://localhost:8772"
    assert wav._rebase(text, origins) == (
        "http://localhost:27001/a http://localhost:87720/b http://localhost:27001"
    )


def test_rebase_is_single_pass_and_cannot_cascade(wav):
    origins = {
        "http://localhost:7770": "http://localhost:27001",
        "http://localhost:27001": "http://localhost:27002",
    }
    text = "shopping http://localhost:7770/ reddit http://localhost:27001/"
    assert wav._rebase(text, origins) == (
        "shopping http://localhost:27001/ reddit http://localhost:27002/"
    )


def test_site_config_origins_must_be_ported_unique_and_out_of_band(wav):
    wav._validate_site_config(_SITE_CONFIG)  # the fixture is valid

    no_port = copy.deepcopy(_SITE_CONFIG)
    no_port["environments"]["__SHOPPING__"]["urls"] = ["http://localhost"]
    with pytest.raises(EnvUnavailable, match="explicit port"):
        wav._validate_site_config(no_port)

    duplicate = copy.deepcopy(_SITE_CONFIG)
    duplicate["environments"]["__REDDIT__"]["urls"] = [_SITE]
    with pytest.raises(EnvUnavailable, match="share origin"):
        wav._validate_site_config(duplicate)

    in_band = copy.deepcopy(_SITE_CONFIG)
    in_band["environments"]["__SHOPPING__"]["urls"] = ["http://localhost:27000"]
    with pytest.raises(EnvUnavailable, match="inside the per-episode container band"):
        wav._validate_site_config(in_band)

    bad_idx = copy.deepcopy(_SITE_CONFIG)
    bad_idx["environments"]["__SHOPPING__"]["active_url_idx"] = "0"
    with pytest.raises(EnvUnavailable, match="non-integer active_url_idx"):
        wav._validate_site_config(bad_idx)


@pytest.mark.asyncio
async def test_boot_holds_one_docker_slot_and_publishes_each_site(wav, booted, monkeypatch):
    task = {**_TASK, "sites": ["reddit", "shopping"]}
    env = wav.LocalWebArenaVerifiedEnv(task=task, cursor=False, extra_tools=["response"])
    slots: list[int] = []

    @contextlib.contextmanager
    def slot():
        slots.append(1)
        yield

    monkeypatch.setattr(wav, "docker_create_slot", slot)
    await env._boot_sites(["reddit", "shopping"])

    assert slots == [1]  # one slot for the whole episode, not one per site
    assert [c.acquire_slot for c in booted] == [False, False]
    assert env.external_resource_id == booted[0].name
    assert wav._EPISODE_CONTAINERS == {booted[0].name: (booted[0].name, booted[1].name)}
    await env.close()
    assert wav._EPISODE_CONTAINERS == {} and env.external_resource_id is None


@pytest.mark.asyncio
async def test_a_slot_wait_failure_starts_no_site(wav, booted, monkeypatch):
    task = {**_TASK, "sites": ["reddit", "shopping"]}
    env = wav.LocalWebArenaVerifiedEnv(task=task, cursor=False, extra_tools=["response"])

    class NoSlot:
        def __enter__(self):
            raise CapacityExhausted("docker daemon slot unavailable", 1.0)

        def __exit__(self, *args):
            return False

    monkeypatch.setattr(wav, "docker_create_slot", NoSlot)
    with pytest.raises(CapacityExhausted, match="slot unavailable"):
        await env._boot_sites(["reddit", "shopping"])
    assert booted == []
    assert env.external_resource_id is None and wav._EPISODE_CONTAINERS == {}


@pytest.mark.asyncio
async def test_close_keeps_the_primary_reported_until_destroy_returns(wav, booted):
    env = wav.LocalWebArenaVerifiedEnv(
        task={**_TASK, "sites": ["reddit"]}, cursor=False, extra_tools=["response"]
    )
    await env._boot_sites(["reddit"])
    (site,) = booted
    reported: list[str | None] = []
    original_destroy = site.destroy

    def destroy():
        reported.append(env.external_resource_id)
        original_destroy()

    site.destroy = destroy
    await env.close()
    assert reported == [site.name]
    assert env.external_resource_id is None and wav._EPISODE_CONTAINERS == {}


def test_clearing_an_old_boot_leaves_a_newer_published_episode_alone(wav):
    old = _FakeSite("reddit", 27000)
    new = _FakeSite("shopping", 27001)
    env = wav.LocalWebArenaVerifiedEnv(
        task={**_TASK, "sites": ["reddit"]}, cursor=False, extra_tools=["response"]
    )
    env._publish_sites([old])
    env._publish_sites([new])

    env._clear_published_sites([old])
    assert env.external_resource_id == new.name
    assert wav._EPISODE_CONTAINERS == {new.name: (new.name,)}

    env._clear_published_sites([new])
    assert env.external_resource_id is None and new.name not in wav._EPISODE_CONTAINERS


@pytest.mark.asyncio
async def test_terminate_asks_for_the_response_json_once_then_ends_unanswered(
    wav, browser, tmp_path
):
    env = wav.LocalWebArenaVerifiedEnv(
        task=_TASK,
        cursor=False,
        extra_tools=["response", "terminate"],
        trajectory_dir=str(tmp_path / "runs"),
    )
    await env.reset()

    first = await env.step([make_tool_call("terminate", {"status": "success"}, call_id="c1")])
    assert not first.terminated and first.reward is None
    assert first.results[0].error == wav._JSON_REQUEST

    second = await env.step([make_tool_call("terminate", {"status": "success"}, call_id="c2")])
    assert second.terminated and second.reward == 0.0
    assert _response(env)["status"] == "UNKNOWN_ERROR"
    assert _response(env)["error_details"].startswith("terminate(")
    await env.close()


@pytest.mark.asyncio
async def test_a_grader_crash_raises_instead_of_scoring_zero(wav, browser, tmp_path, monkeypatch):
    monkeypatch.setenv("FAKE_GRADER_FAIL", "1")
    env = wav.LocalWebArenaVerifiedEnv(
        task=_TASK, cursor=False, extra_tools=["response"], trajectory_dir=str(tmp_path / "runs")
    )
    await env.reset()
    with pytest.raises(RuntimeError, match="eval-tasks failed for task 7 .*grader crashed"):
        await env.step(make_no_tool_call_final_actions(_ANSWER))
    assert "grader crashed" in (env.task_dir / "grader.log").read_text()
    await env.close()


@pytest.mark.asyncio
async def test_a_grader_timeout_raises_with_its_partial_output(wav, browser, monkeypatch):
    monkeypatch.setenv("FAKE_GRADER_HANG", "1")
    monkeypatch.setattr(wav, "_GRADER_TIMEOUT_S", 1.0)
    env = wav.LocalWebArenaVerifiedEnv(
        task=_TASK, cursor=False, extra_tools=["response"], trajectory_dir=""
    )
    await env.reset()
    with pytest.raises(RuntimeError, match=r"task 7 \(timed out after 1 s\): grading task 7$"):
        await env.step(make_no_tool_call_final_actions(_ANSWER))
    assert "grading task 7" in (env.task_dir / "grader.log").read_text()
    await env.close()


@pytest.mark.asyncio
async def test_trajectory_dir_expands_home(wav, browser, tmp_path):
    env = wav.LocalWebArenaVerifiedEnv(
        task=_TASK, cursor=False, extra_tools=["response"], trajectory_dir="~/runs"
    )
    await env.reset()
    assert env.task_dir.parent.parent == tmp_path / "runs"  # the fixture's HOME
    await env.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("keep", [False, True])
async def test_close_deletes_a_temp_episode_root_and_keeps_a_trajectory_dir(
    wav, browser, tmp_path, keep
):
    trajectory_dir = str(tmp_path / "runs") if keep else ""
    env = wav.LocalWebArenaVerifiedEnv(
        task=_TASK, cursor=False, extra_tools=["response"], trajectory_dir=trajectory_dir
    )
    await env.reset()
    result = await env.step(make_no_tool_call_final_actions(_ANSWER))
    eval_result = env.task_dir / "eval_result.json"
    assert result.reward == 1.0 and eval_result.exists()
    # The grader resolves the HAR's URLs with the episode's site config.
    assert json.loads(eval_result.read_text())["shopping_urls"] == ["http://localhost:27000"]

    await env.close()
    assert eval_result.exists() is keep


def test_health_names_the_missing_playwright_and_grader(wav, monkeypatch):
    services = wav.WebArenaVerifiedServices()
    real_which = wav.shutil.which
    monkeypatch.setattr(
        wav.shutil,
        "which",
        lambda name: "/usr/bin/docker" if name == "docker" else real_which(name),
    )
    monkeypatch.setattr(wav.importlib.util, "find_spec", lambda name: None)
    with pytest.raises(EnvDepsMissingError, match="playwright is not installed"):
        services.health("webarena_verified")

    monkeypatch.setattr(wav.importlib.util, "find_spec", lambda name: object())
    monkeypatch.setattr(wav, "_GRADER_BIN", "/nonexistent/webarena-verified")
    with pytest.raises(EnvDepsMissingError, match="server_kwargs.grader_bin"):
        services.health("webarena_verified")

    monkeypatch.setattr(wav, "_GRADER_BIN", sys.executable)
    services.health("webarena_verified")


def test_health_and_ensure_report_missing_docker(wav, monkeypatch):
    services = wav.WebArenaVerifiedServices()
    monkeypatch.setattr(wav.importlib.util, "find_spec", lambda name: object())
    monkeypatch.setattr(wav, "_GRADER_BIN", sys.executable)
    real_which = wav.shutil.which
    monkeypatch.setattr(
        wav.shutil,
        "which",
        lambda name: None if name == "docker" else real_which(name),
    )
    with pytest.raises(EnvDepsMissingError, match="docker CLI not found"):
        services.health("webarena_verified")
    with pytest.raises(EnvDepsMissingError, match="docker CLI not found"):
        services.ensure("webarena_verified")


def test_default_reset_timeout_covers_two_site_boots(wav):
    # Two serial site boots: 180 s docker-run cap each + the ready wait each.
    assert wav.CFG.make_kwargs["reset_timeout"] >= 2 * (180.0 + wav._SITE_BOOT_TIMEOUT_S)


def test_task_metadata_carries_mutating(wav):
    assert wav._task_metadata(_TASK).others["mutating"] is False
    assert wav._task_metadata({**_TASK, "mutating": True}).others["mutating"] is True
