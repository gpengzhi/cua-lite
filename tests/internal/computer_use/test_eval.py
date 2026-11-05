from pathlib import Path

from internal.computer_use.eval import _task_current_date


def test_task_current_date_reads_static_task_class_value(tmp_path: Path) -> None:
    task_dir = tmp_path / "evaluation_examples" / "task_class"
    task_dir.mkdir(parents=True)
    (task_dir / "task_002.py").write_text(
        'class Task002:\n    task_current_date = "2025-08-01"\n',
        encoding="utf-8",
    )

    assert _task_current_date(tmp_path, "002") == "2025-08-01"


def test_task_current_date_is_optional(tmp_path: Path) -> None:
    assert _task_current_date(tmp_path, "001") is None
