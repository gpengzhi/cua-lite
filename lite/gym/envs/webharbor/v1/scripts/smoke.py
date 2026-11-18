"""End-to-end check of webharbor.v1 without a model: scripted episodes, real verifiers.

Each case boots a real site + browser container pair on task ``amazon--0`` ("Search an
Xbox Wireless controller with green color and rated above 4 stars", answer-only, the
database must stay unchanged) and is graded by the task's own verifier:

* ``pass``  -- open the green controller's product page, answer with its facts -> 1.0
* ``fail``  -- answer at once with no facts                                    -> 0.0
* ``guard`` -- ``goto`` an outside site is a model-visible error, and the browser
               stays on the mirror (not graded)

``--repeat N`` runs N copies of every case at once: N container pairs on the same site,
each must still score as if alone (fresh database per episode).

Run on a host with docker, ``cua-lite/webharbor.webvoyager:latest``,
``wildawm/webharbor:amazon-v1`` and the catalog (``scripts/install.sh``)::

    uv run python lite/gym/envs/webharbor/v1/scripts/smoke.py
    uv run python lite/gym/envs/webharbor/v1/scripts/smoke.py --cases pass
    uv run python lite/gym/envs/webharbor/v1/scripts/smoke.py --server http://127.0.0.1:30200
    uv run python lite/gym/envs/webharbor/v1/scripts/smoke.py --cases pass fail --repeat 8
"""

from __future__ import annotations

import argparse
import asyncio
import os
import sys
import time

ENV_ID = "webharbor.v1"
TASK = "amazon--0"
SITE = "http://localhost:40001"
PRODUCT_URL = f"{SITE}/product/xbox-wireless-controller-velocity-green"
PASS_ANSWER = (
    "The Xbox Wireless Controller - Velocity Green costs $64.99 and is rated 4.7 stars "
    "(28,430 ratings), so it is rated above 4 stars."
)
CASES = ("pass", "fail", "guard")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--server", default="", help="env-server URL; empty runs the env in-process")
    p.add_argument("--cases", nargs="+", default=list(CASES), choices=CASES)
    p.add_argument("--repeat", type=int, default=1, help="concurrent copies of each case")
    return p.parse_args()


async def run_case(gym, case: str) -> tuple[bool, str]:
    from lite.core.tools.calls import make_tool_call

    env = gym.make(f"{ENV_ID}@{TASK}", extra_tools=["goto", "response"], max_steps=5)
    try:
        await env.reset()
        if case == "guard":
            result = await env.step(
                [make_tool_call("goto", {"url": "https://www.amazon.com/"}, call_id="g1")]
            )
            tool = result.results[0]
            url = (tool.metadata or {}).get("url", "")
            ok = bool(tool.error) and url.startswith(SITE) and not result.terminated
            return ok, f"error={tool.error!r} url={url}"
        if case == "pass":
            await env.step([make_tool_call("goto", {"url": PRODUCT_URL}, call_id="p1")])
            answer = PASS_ANSWER
        else:
            answer = "I could not find it."
        result = await env.step([make_tool_call("response", {"text": answer}, call_id="r1")])
        verifier = result.info.get("verifier") or {}
        want = 1.0 if case == "pass" else 0.0
        return result.reward == want, (
            f"reward={result.reward} (want {want}) checks passed={verifier.get('checks_passed')} "
            f"failed={verifier.get('checks_failed')}"
        )
    finally:
        await env.close()


async def main() -> int:
    args = parse_args()
    if args.server:
        os.environ["CUA_LITE_ENV_SERVER_URL"] = args.server
    import lite.gym as gym

    print(f"mode: {args.server or 'local env'}; task {ENV_ID}@{TASK}; repeat {args.repeat}")
    failed = 0
    for case in args.cases:
        start = time.monotonic()
        # Report every copy, then fail the run on any miss.
        outcomes = await asyncio.gather(
            *(run_case(gym, case) for _ in range(args.repeat)),
            return_exceptions=True,
        )
        elapsed = time.monotonic() - start
        for outcome in outcomes:
            if isinstance(outcome, BaseException):
                ok, detail = False, f"{type(outcome).__name__}: {outcome}"
            else:
                ok, detail = outcome
            failed += not ok
            print(f"{'PASS' if ok else 'FAIL'} {case:5s} {elapsed:6.1f}s  {detail}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
