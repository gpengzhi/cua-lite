"""webharbor.v1 env (main.py) against a fake container pair and a fake browser RPC.

Run:
    uv run pytest tests/gym/envs/webharbor/v1/test_webharbor_v1_env.py
"""

from __future__ import annotations

import base64
import io

import pytest

from lite.core.tools import make_tool_call
from lite.gym.envs.webharbor.v1 import main as m
from lite.gym.errors import EnvDepsMissingError, WebHarborVerifierError

_TASK = {
    "instruction": "Find a Blue iPhone 12 Pro 128gb and add to cart.\n\nUse only this local site.",
    "site": "amazon",
    "port": 40001,
    "db_name": "amazon_store.db",
    "start_url": "http://localhost:40001/",
    "verify_module": "verify_5",
    "uses_llm_judge": False,
    "upstream_task_id": "Amazon--5",
    "task_ques": "Find a Blue iPhone 12 Pro 128gb and add to cart.",
    "upstream_url": "https://www.amazon.com/",
    "webharbor_revision": "381dbd98",
    "site_image": "wildawm/webharbor:amazon-v1",
    "split": "eval",
    "subsets": ["test", "webvoyager"],
}


def _png_b64() -> str:
    from PIL import Image

    buf = io.BytesIO()
    Image.new("RGB", (8, 8), (10, 20, 30)).save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()


class FakePair:
    name = "lite-env-30200-sess-webharbor.v1-amazon--5-abc123"
    base_url = "http://localhost:26042"

    def __init__(self, grade_result=None):
        self.started = self.destroyed = False
        self.grade_calls: list[dict] = []
        self.grade_result = grade_result or {
            "reward": 1,
            "verdict": {"pass": True, "evidence": ["PASS nav"]},
            "checks_passed": 1,
            "checks_failed": 0,
            "error": None,
        }

    def start(self):
        self.started = True

    def destroy(self):
        self.destroyed = True

    def grade(self, **kwargs):
        self.grade_calls.append(kwargs)
        if isinstance(self.grade_result, Exception):
            raise self.grade_result
        return self.grade_result


def _install(monkeypatch, fake: FakePair) -> FakePair:
    """Route the env's container factory, image probe and tests store to fakes;
    the typing name is derived from the fake tests tar, so tests can tell it came
    from there."""
    monkeypatch.setattr(m.WebHarborV1ContainerFactory, "build", lambda self: fake)
    monkeypatch.setattr(m, "_site_image_present", lambda image: True)
    monkeypatch.setattr(
        m, "task_tests_tar", lambda archive, task_id: f"{archive.name}|{task_id}".encode()
    )
    monkeypatch.setattr(m, "task_typing_action", lambda tests_tar: f"typed@{tests_tar.decode()}")
    return fake


@pytest.fixture()
def pair(monkeypatch):
    return _install(monkeypatch, FakePair())


def _env(*, task=None, rpc=None, **kwargs):
    env = m.WebHarborV1Env(
        task_id="amazon--5", task=task or dict(_TASK), extra_tools=["response"], **kwargs
    )
    bodies: dict[str, list[dict]] = {}

    def route(path, body, **_):
        bodies.setdefault(path, []).append(body)
        if rpc and path in rpc:
            return rpc[path](body)
        if path == "/reset":
            return {
                "instance_id": "i1",
                "screenshot_b64": _png_b64(),
                "url": _TASK["start_url"],
                "title": "Amazon",
            }
        if path == "/step":
            name = body["actions"][0]["name"]
            return {
                "screenshots_b64": [_png_b64()],
                "terminated": name == "response",
                "truncated": False,
                "executed": [],
                "errors": [],
                "action_errors": [],
                "downloads": [],
                "url": "http://localhost:40001/bag",
                "title": "Bag",
                "answer": "Added it." if name == "response" else None,
            }
        if path == "/finalize":
            return {"run_dir": "/tmp/wh_run_dir", "steps": 1, "termination_reason": "agent_done"}
        return {"ok": True}

    env._post = route
    return env, bodies


async def test_reset_boots_the_pair_and_sends_the_verifier_fields(pair):
    env, bodies = _env()
    obs = await env.reset()
    assert pair.started and env.external_resource_id == pair.name
    assert obs.image.startswith(b"\x89PNG") and obs.text == _TASK["instruction"]
    sent = bodies["/reset"][0]
    assert sent["upstream_task_id"] == "Amazon--5" and sent["task_ques"] == _TASK["task_ques"]
    assert sent["start_url"] == "http://localhost:40001/" and sent["max_steps"] == m._MAX_STEPS
    assert sent["typing_action"] == "typed@amazon.tar.gz|amazon--5"
    assert sent["run_package"] == {}  # amazon's verifiers take the common layout


@pytest.mark.parametrize(
    ("site", "run_package", "sent"),
    [
        ("craigslist", None, {"screenshot_refs_at_root": True}),
        ("phet_simulations", None, {"unique_screenshot_names": True}),
        (
            "drugs_com",
            None,
            {"action_vocabulary": ["click", "input", "scroll", "navigate", "go_back", "done"]},
        ),
        (
            "amazon",
            {"amazon": {"screenshot_refs_at_root": True}},
            {"screenshot_refs_at_root": True},
        ),
    ],
)
async def test_reset_sends_the_sites_run_package_layout(pair, site, run_package, sent):
    """configs/default.yaml's run_package keys the verifiers' run-package
    layouts by catalog site; a rollout's run_package overrides them per site."""
    env, bodies = _env(task={**_TASK, "site": site}, run_package=run_package)
    await env.reset()
    assert bodies["/reset"][0]["run_package"] == sent


@pytest.mark.parametrize(
    "missing",
    [
        FileNotFoundError("[Errno 2] No such file or directory: 'amazon.tar.gz'"),
        ValueError("amazon.tar.gz holds no tests for amazon--5"),
    ],
    ids=["no-archive", "stale-archive"],
)
async def test_missing_verifier_tests_fail_the_reset_before_booting(pair, monkeypatch, missing):
    """The task's tests are read at reset, so an incomplete install fails there
    with an install hint instead of at the grade after a whole episode."""

    def unavailable(archive, task_id):
        raise missing

    monkeypatch.setattr(m, "task_tests_tar", unavailable)
    env, _ = _env()
    with pytest.raises(EnvDepsMissingError, match="verifier tests for amazon--5") as raised:
        await env.reset()
    assert raised.value.install.endswith(" tasks") and not pair.started


async def test_response_ends_the_episode_with_the_verifier_reward(pair):
    env, bodies = _env()
    await env.reset()
    r = await env.step([make_tool_call("response", {"text": "Added it."}, call_id="c1")])
    assert r.terminated is True and r.reward == 1.0
    assert (
        r.info["verifier"]["pass"] is True
        and r.info["verifier"]["termination_reason"] == "agent_done"
    )
    assert "/finalize" in bodies
    graded = pair.grade_calls[0]
    assert graded["verify_module"] == "verify_5" and graded["judge_env"] == {}
    assert graded["tests_tar"] == b"amazon.tar.gz|amazon--5"


async def test_failing_verdict_scores_zero(monkeypatch):
    _install(
        monkeypatch,
        FakePair(
            {
                "reward": 0,
                "verdict": {"pass": False, "reason": "Missing browser evidence"},
                "checks_passed": 0,
                "checks_failed": 2,
                "error": None,
            }
        ),
    )
    env, _ = _env()
    await env.reset()
    r = await env.step([make_tool_call("response", {"text": "no idea"}, call_id="c1")])
    assert r.reward == 0.0 and r.info["verifier"]["checks_failed"] == 2
    assert r.info["verifier"]["reason"] == "Missing browser evidence"


async def test_running_out_of_steps_is_graded(pair):
    env, _ = _env(
        max_steps=1,
        rpc={
            "/step": lambda body: {
                "screenshots_b64": [_png_b64()],
                "terminated": False,
                "truncated": True,
                "executed": [],
                "errors": [],
                "action_errors": [],
                "downloads": [],
                "url": "",
                "title": "",
                "answer": None,
            }
        },
    )
    await env.reset()
    r = await env.step([make_tool_call("click", {"coordinate": [500, 500]}, call_id="c1")])
    assert r.truncated is True and r.reward == 1.0 and pair.grade_calls


async def test_no_verdict_propagates_instead_of_scoring(monkeypatch):
    _install(
        monkeypatch,
        FakePair(WebHarborVerifierError("no verdict", kind="no_verdict", task="amazon--5")),
    )
    env, _ = _env()
    await env.reset()
    with pytest.raises(WebHarborVerifierError):
        await env.step([make_tool_call("response", {"text": "x"}, call_id="c1")])


async def test_llm_judge_task_needs_a_judge(pair, monkeypatch):
    for var in (
        "WEBHARBOR_V1_JUDGE_MODEL",
        "WEBHARBOR_V1_JUDGE_BASE_URL",
        "WEBHARBOR_V1_JUDGE_API_KEY_VAR",
    ):
        monkeypatch.delenv(var, raising=False)
    task = {**_TASK, "uses_llm_judge": True}
    env, _ = _env(task=task)
    with pytest.raises(EnvDepsMissingError, match="LLM judge"):
        await env.reset()
    assert not pair.started

    monkeypatch.setenv("WH_TEST_JUDGE_KEY", "sk-test")
    env, _ = _env(
        task=task,
        judge={
            "model": "gpt-4.1",
            "base_url": "https://judge.example/v1",
            "api_key_env_var": "WH_TEST_JUDGE_KEY",
        },
    )
    await env.reset()
    await env.step([make_tool_call("response", {"text": "x"}, call_id="c1")])
    assert pair.grade_calls[0]["judge_env"] == {
        "OPENAI_API_KEY": "sk-test",
        "OPENAI_BASE_URL": "https://judge.example/v1",
        "JUDGE_MODEL": "gpt-4.1",
    }


async def test_full_endpoint_judge_sites_get_the_completed_chat_url(pair, monkeypatch):
    """versus and merriam_webster POST to OPENAI_BASE_URL as the complete chat
    endpoint (their verify_lib passes the URL to Request as-is), so the env hands
    them base_url + /chat/completions; other judge sites get the raw base URL and
    append the path themselves."""
    for var, val in (
        ("WEBHARBOR_V1_JUDGE_MODEL", "gpt-4.1"),
        ("WEBHARBOR_V1_JUDGE_BASE_URL", "https://judge.example/v1"),
        ("WEBHARBOR_V1_JUDGE_API_KEY_VAR", "WH_TEST_JUDGE_KEY"),
        ("WH_TEST_JUDGE_KEY", "sk-test"),
    ):
        monkeypatch.setenv(var, val)
    for site, want in (
        ("versus", "https://judge.example/v1/chat/completions"),
        ("merriam_webster", "https://judge.example/v1/chat/completions"),
        ("amazon", "https://judge.example/v1"),
    ):
        env, _ = _env(task={**_TASK, "site": site, "uses_llm_judge": True})
        await env.reset()
        await env.step([make_tool_call("response", {"text": "x"}, call_id="c1")])
        assert pair.grade_calls[-1]["judge_env"]["OPENAI_BASE_URL"] == want


async def test_missing_site_image_fails_fast_with_pull_hint(monkeypatch):
    monkeypatch.setattr(m, "_site_image_present", lambda image: False)
    env, _ = _env()
    with pytest.raises(EnvDepsMissingError, match="amazon-v1") as raised:
        await env.reset()
    assert "pull --sites amazon" in raised.value.install


async def test_close_destroys_the_pair(pair):
    env, bodies = _env()
    await env.reset()
    await env.close()
    assert "/close" in bodies and pair.destroyed and env.external_resource_id is None
    await env.close()  # idempotent


def _png_bytes(color: tuple[int, int, int]) -> bytes:
    from PIL import Image

    buf = io.BytesIO()
    Image.new("RGB", (8, 8), color).save(buf, format="PNG")
    return buf.getvalue()


async def test_rebound_actions_keep_their_frame_slots(pair):
    """wait/key admission rebinds the action dict; frame pairing must follow the
    ORIGINAL slot identity. A mixed batch (sent + host-rejected) used to repeat
    the pre-wait screenshot for the wait's slot (review finding: id() pairing)."""
    import base64

    click_png, wait_png = _png_bytes((1, 2, 3)), _png_bytes((4, 5, 6))

    def two_frames(body):
        return {
            "screenshots_b64": [
                base64.b64encode(click_png).decode(),
                base64.b64encode(wait_png).decode(),
            ],
            "terminated": False,
            "truncated": False,
            "executed": [],
            "errors": [],
            "action_errors": [],
            "downloads": [],
            "url": "",
            "title": "",
            "answer": None,
        }

    env, _ = _env(rpc={"/step": two_frames})
    await env.reset()
    result = await env.step(
        [
            make_tool_call("click", {"coordinate": [10, 10]}, call_id="c1"),
            make_tool_call("wait", {"duration": 1.0}, call_id="w1"),
            make_tool_call("goto", {"url": "http://x/"}, call_id="g1"),  # not offered -> rejected
        ]
    )
    frames = list(result.results[0].images)
    assert frames == [click_png, wait_png, wait_png], (
        "the wait slot must carry the wait's frame; a stale repeat means the "
        "rebound action lost its slot identity"
    )


async def test_a_leading_rejected_slot_repeats_the_observation_the_model_acted_on(pair):
    """A host-rejected call changed nothing, so its frame is the one before it:
    for the first slot that is the previous observation, not the frame of the
    action after it."""
    reset_png, click_png = _png_bytes((10, 20, 30)), _png_bytes((1, 2, 3))

    def one_frame(body):
        return {
            "screenshots_b64": [base64.b64encode(click_png).decode()],
            "terminated": False,
            "truncated": False,
            "executed": [],
            "errors": [],
            "action_errors": [],
            "downloads": [],
            "url": "",
            "title": "",
            "answer": None,
        }

    env, _ = _env(rpc={"/step": one_frame})
    await env.reset()  # its observation is the (10, 20, 30) frame
    result = await env.step(
        [
            make_tool_call("goto", {"url": "http://x/"}, call_id="g1"),  # not offered -> rejected
            make_tool_call("click", {"coordinate": [10, 10]}, call_id="c1"),
        ]
    )
    (click,) = [r for r in result.results if r.tool_call_id == "c1"]
    assert list(click.images) == [reset_png, click_png]


async def test_post_maps_sidecar_failures_to_typed_errors(monkeypatch, pair):
    """Non-capacity sidecar failures are terminal typed errors, not bare
    RuntimeError/URLError (which the remote client classifies retryable)."""
    import io
    import urllib.error
    import urllib.request
    from functools import partial

    from lite.gym.errors import is_retryable

    env, _ = _env()
    await env.reset()
    # _env() routes _post to a fake; this test exercises the REAL transport
    # against a monkeypatched urlopen, so rebind the original method.
    env._post = partial(m.WebHarborV1Env._post, env)

    def raise_500(req, timeout=None):
        raise urllib.error.HTTPError(
            str(req.full_url), 500, "Internal Server Error", None, io.BytesIO(b"boom")
        )

    def raise_urlerror(req, timeout=None):
        raise urllib.error.URLError("connection refused")

    monkeypatch.setattr(m.urllib.request, "urlopen", raise_500)
    with pytest.raises(m.WebHarborSidecarError, match="returned 500") as raised:
        await env.step([make_tool_call("click", {"coordinate": [1, 2]}, call_id="c1")])
    assert is_retryable(raised.value) is False

    monkeypatch.setattr(m.urllib.request, "urlopen", raise_urlerror)
    with pytest.raises(m.WebHarborSidecarError, match="unreachable"):
        await env.step([make_tool_call("click", {"coordinate": [1, 2]}, call_id="c2")])
