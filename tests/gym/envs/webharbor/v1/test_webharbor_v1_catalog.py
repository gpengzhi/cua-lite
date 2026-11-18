"""webharbor.v1 catalog ingestion: Harbor task dirs + registry.json -> catalog rows.

Run:
    uv run pytest tests/gym/envs/webharbor/v1/test_webharbor_v1_catalog.py
"""

from __future__ import annotations

import io
import json
import tarfile
from pathlib import Path

import pytest

from lite.gym.envs.webharbor.v1.catalog import (
    build_catalog,
    catalog_row,
    task_subsets,
    task_typing_action,
    uses_llm_judge,
)


def _task_dir(
    root: Path,
    task_id: str,
    *,
    verify_src: str = "print('{}')\n",
    helpers: dict[str, str] | None = None,
    env_overrides: dict[str, str] | None = None,
    typed: str = "type",
) -> Path:
    site, n = task_id.rsplit("--", 1)
    env = {
        "WH_SITE": site,
        "WH_PORT": "40001",
        "WH_DB_NAME": f"{site}.db",
        "WH_TASK_ID": f"{site.capitalize()}--{n}",
        "WH_TASK_QUES": f"Question {n}?",
        "WH_START_URL": "http://localhost:40001/",
        "WH_VERIFY_MODULE": f"verify_{n}",
        **(env_overrides or {}),
    }
    d = root / "tasks" / task_id
    (d / "tests").mkdir(parents=True)
    env_toml = "\n".join(f'{k} = "{v}"' for k, v in env.items() if v)
    (d / "task.toml").write_text(
        f'version = "1.0"\n[task]\nname = "webharbor/{task_id}"\n'
        f'[metadata]\nupstream_url = "https://{site}.example/"\nwebharbor_revision = "abc"\n'
        f'[environment]\ndocker_image = "wildawm/webharbor:{site}-v1"\n'
        f"[environment.env]\n{env_toml}\n"
        f"[agent]\ntimeout_sec = 1800.0\n[verifier]\ntimeout_sec = 300.0\n",
        encoding="utf-8",
    )
    (d / "instruction.md").write_text(
        f"Question {n}?\n\nUse only the local mirror.\n", encoding="utf-8"
    )
    (d / "tests" / f"verify_{n}.py").write_text(verify_src, encoding="utf-8")
    # The slice of upstream's builder the catalog reads: its browser-use verb map.
    (d / "tests" / "build_trajectory.py").write_text(
        f'GUI_VERB_MAP = {{\n    "clicked": "click",\n    "typed": "{typed}",\n}}\n',
        encoding="utf-8",
    )
    for name, src in (helpers or {}).items():
        (d / "tests" / f"{name}.py").write_text(src, encoding="utf-8")
    return d


def test_task_subsets_keep_every_overlapping_subset_and_skip_the_all_tasks_entry():
    registry = [
        {"name": "webharbor", "tasks": [{"name": "a--0"}, {"name": "a--1"}]},
        {"name": "webharbor-test", "tasks": [{"name": "a--0"}]},
        {"name": "webharbor-webvoyager", "tasks": [{"name": "a--0"}]},
        {"name": "webharbor-train", "tasks": [{"name": "a--1"}]},
    ]
    assert task_subsets(registry) == {"a--0": ["test", "webvoyager"], "a--1": ["train"]}


def test_task_subsets_reject_unknown_dataset_names():
    with pytest.raises(ValueError, match="unexpected dataset name"):
        task_subsets([{"name": "other-test", "tasks": []}])


def test_catalog_row_maps_task_toml_and_split(tmp_path):
    d = _task_dir(tmp_path, "amazon--5")
    row = catalog_row(d, ["test", "webvoyager"])
    assert row["site"] == "amazon" and row["port"] == 40001
    assert row["verify_module"] == "verify_5"
    assert row["upstream_task_id"] == "Amazon--5"
    assert row["site_image"] == "wildawm/webharbor:amazon-v1"
    assert row["instruction"].startswith("Question 5?")
    assert row["split"] == "eval" and row["subsets"] == ["test", "webvoyager"]
    assert row["uses_llm_judge"] is False
    assert catalog_row(_task_dir(tmp_path, "amazon--6"), ["train"])["split"] == "train"


def _tests_tar(task_dir: Path) -> bytes:
    """The task's tests as ``task_tests_tar`` hands them out: rooted at ``tests/``."""
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as tar:
        tar.add(task_dir / "tests", arcname="tests")
    return buf.getvalue()


def test_task_typing_action_is_the_task_builders_name_for_typed_text(tmp_path):
    """Upstream builders name typing ``type`` on most sites and ``input`` on some
    (amtrak, drugs-com, ...); each task's verifier matches its own builder."""
    assert task_typing_action(_tests_tar(_task_dir(tmp_path, "cvs--0"))) == "type"
    amtrak = _task_dir(tmp_path, "amtrak--5", typed="input")
    assert task_typing_action(_tests_tar(amtrak)) == "input"

    no_map = _task_dir(tmp_path, "amtrak--6")
    (no_map / "tests" / "build_trajectory.py").write_text("OTHER = {}\n", encoding="utf-8")
    with pytest.raises(ValueError, match=r"GUI_VERB_MAP\['typed'\]"):
        task_typing_action(_tests_tar(no_map))
    (no_map / "tests" / "build_trajectory.py").unlink()
    with pytest.raises(ValueError, match=r"GUI_VERB_MAP\['typed'\]"):
        task_typing_action(_tests_tar(no_map))


def test_catalog_row_rejects_missing_env_keys(tmp_path):
    d = _task_dir(tmp_path, "amazon--5", env_overrides={"WH_DB_NAME": ""})
    with pytest.raises(ValueError, match="WH_DB_NAME"):
        catalog_row(d, [])


def test_catalog_row_rejects_missing_verifier(tmp_path):
    d = _task_dir(tmp_path, "amazon--5")
    (d / "tests" / "verify_5.py").unlink()
    with pytest.raises(ValueError, match="verify_5.py is missing"):
        catalog_row(d, [])


def test_uses_llm_judge_follows_local_imports_and_ignores_definitions(tmp_path):
    lib = "def llm_text_match(a, b):\n    return _chat(a)\n"
    direct = _task_dir(
        tmp_path,
        "site--0",
        verify_src="from verify_lib import llm_text_match\nllm_text_match(1, 2)\n",
        helpers={"verify_lib": lib},
    )
    assert uses_llm_judge(direct / "tests", "verify_0") is True

    defined_only = _task_dir(
        tmp_path, "site--1", verify_src="import verify_lib\n", helpers={"verify_lib": lib}
    )
    assert uses_llm_judge(defined_only / "tests", "verify_1") is False

    via_helper = _task_dir(
        tmp_path,
        "site--2",
        verify_src="t = __import__('answer_checks').check(1)\n",
        helpers={
            "answer_checks": "from verify_lib import llm_screenshot_shows\n"
            "def check(x):\n    return llm_screenshot_shows(x, 'y')\n",
            "verify_lib": lib,
        },
    )
    assert uses_llm_judge(via_helper / "tests", "verify_2") is True


def test_uses_llm_judge_ignores_advisory_helpers_and_prose(tmp_path):
    lib = (
        "def llm_text_match(a, b):\n    return llm_text_match_raw(a, b)\n"
        "def advisory_llm_answer(judge, a, b):\n"
        "    '''Never load-bearing: records llm_text_match(a, b) as a note.'''\n"
        "    ok, why = llm_text_match(a, b)\n    judge.note(why)\n"
    )
    advisory = _task_dir(
        tmp_path,
        "site--3",
        verify_src=(
            "import verify_lib\n# could use llm_text_match(x) here\n"
            "verify_lib.advisory_llm_answer(j, 1, 2)\n"
        ),
        helpers={"verify_lib": lib},
    )
    assert uses_llm_judge(advisory / "tests", "verify_3") is False


def test_build_catalog_covers_registry_tasks(tmp_path):
    _task_dir(tmp_path, "amazon--0")
    _task_dir(tmp_path, "amazon--1")
    (tmp_path / "registry.json").write_text(
        json.dumps(
            [
                {
                    "name": "webharbor",
                    "tasks": [
                        {"name": "amazon--0", "path": "tasks/amazon--0"},
                        {"name": "amazon--1", "path": "tasks/amazon--1"},
                    ],
                },
                {
                    "name": "webharbor-train",
                    "tasks": [{"name": "amazon--1", "path": "tasks/amazon--1"}],
                },
            ]
        ),
        encoding="utf-8",
    )
    catalog = build_catalog(tmp_path)
    assert set(catalog) == {"amazon--0", "amazon--1"}
    assert catalog["amazon--0"]["split"] == "eval" and catalog["amazon--0"]["subsets"] == []
    assert catalog["amazon--1"]["split"] == "train"


def test_tests_archive_round_trip_yields_one_task_rooted_at_tests(tmp_path):
    import io
    import tarfile

    from lite.gym.envs.webharbor.v1.catalog import pack_tests, task_tests_tar

    _task_dir(tmp_path, "amazon--0", helpers={"verify_lib": "X = 1\n"})
    _task_dir(tmp_path, "amazon--1")
    catalog = {tid: {"site": "amazon"} for tid in ("amazon--0", "amazon--1")}
    pack_tests(tmp_path, catalog, tmp_path / "out")
    assert [p.name for p in (tmp_path / "out").iterdir()] == ["amazon.tar.gz"]

    blob = task_tests_tar(tmp_path / "out" / "amazon.tar.gz", "amazon--0")
    with tarfile.open(fileobj=io.BytesIO(blob)) as tar:
        names = sorted(tar.getnames())
        assert tar.extractfile("tests/verify_lib.py").read() == b"X = 1\n"
    assert names == [
        "tests",
        "tests/build_trajectory.py",
        "tests/verify_0.py",
        "tests/verify_lib.py",
    ]

    with pytest.raises(ValueError, match="no tests for amazon--9"):
        task_tests_tar(tmp_path / "out" / "amazon.tar.gz", "amazon--9")


def test_catalog_row_rejects_start_url_off_the_task_mirror(tmp_path):
    """A start_url not on the task's own localhost:<WH_PORT> mirror can never
    reset (the sidecar rejects other origins), so the catalog must refuse it."""
    off_port = _task_dir(
        tmp_path, "amazon--5", env_overrides={"WH_START_URL": "http://localhost:40002/"}
    )
    with pytest.raises(ValueError, match="own mirror"):
        catalog_row(off_port, [])

    off_site = _task_dir(
        tmp_path, "amazon--6", env_overrides={"WH_START_URL": "https://www.amazon.com/"}
    )
    with pytest.raises(ValueError, match="WH_START_URL"):
        catalog_row(off_site, [])


def test_catalog_row_rejects_missing_toml_sections_with_clear_errors(tmp_path):
    """Optional-in-Harbor toml sections must fail as the module's own
    ValueError, not a raw KeyError mid-build."""
    no_env = _task_dir(tmp_path, "amazon--5")
    (no_env / "task.toml").write_text(
        'version = "1.0"\n[task]\nname = "webharbor/amazon--5"\n', encoding="utf-8"
    )
    with pytest.raises(ValueError, match=r"\[environment.env\] table"):
        catalog_row(no_env, [])

    no_image = _task_dir(tmp_path, "amazon--6")
    (no_image / "task.toml").write_text(
        (no_image / "task.toml")
        .read_text(encoding="utf-8")
        .replace('docker_image = "wildawm/webharbor:amazon-v1"\n', ""),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="docker_image"):
        catalog_row(no_image, [])
