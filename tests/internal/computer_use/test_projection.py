from __future__ import annotations

import pytest

from internal.computer_use.projection import MiCUAProjection, extract_final_answer


def _name(call: dict) -> str:
    return call["function"]["name"]


def _arguments(call: dict) -> dict:
    return call["function"]["arguments"]


def test_code_projects_to_no_lite_call() -> None:
    projected = MiCUAProjection().project("<code>print('x')</code>", ["CODE"])

    assert projected.control == "CODE"
    assert projected.calls == ()
    assert projected.answer is None


def test_done_with_answer_projects_to_response() -> None:
    projected = MiCUAProjection().project(
        "<intent>Done.</intent>\n[answer] 2 files",
        ["DONE"],
    )

    assert projected.answer == "2 files"
    assert _name(projected.calls[0]) == "response"
    assert _arguments(projected.calls[0]) == {"text": "2 files"}


def test_done_without_answer_projects_to_successful_terminate() -> None:
    projected = MiCUAProjection().project("<intent>Done.</intent>", ["DONE"])

    assert projected.answer is None
    assert _name(projected.calls[0]) == "terminate"
    assert _arguments(projected.calls[0]) == {"status": "success"}


def test_fail_projects_to_failed_terminate() -> None:
    projected = MiCUAProjection().project("bad response", ["FAIL"])

    assert _name(projected.calls[0]) == "terminate"
    assert _arguments(projected.calls[0])["status"] == "failure"


def test_answer_marker_must_be_the_final_response_suffix() -> None:
    assert extract_final_answer("<code>print('[answer] decoy')</code>") is None
    assert extract_final_answer("x\n[answer] first line\nsecond line") == "first line\nsecond line"


def test_ask_user_is_rejected_when_disabled() -> None:
    with pytest.raises(ValueError, match="ask_user is disabled"):
        MiCUAProjection().project("question", [])
