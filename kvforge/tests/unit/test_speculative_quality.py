from __future__ import annotations

from kvforge.benchmark.speculative_quality import QUALITY_TASKS, summarize_quality_records


def _records(*, wrong_task: str | None = None) -> list[dict[str, object]]:
    return [
        {
            "task_id": task.task_id,
            "status": "ok",
            "answer": "A" if task.task_id == wrong_task else task.expected,
            "correct": task.task_id != wrong_task,
            "error": "",
        }
        for task in QUALITY_TASKS
    ]


def test_quality_summary_scores_expected_answers_and_strict_format() -> None:
    result = summarize_quality_records(_records(wrong_task="arithmetic-add"))
    assert result["task_count"] == 16
    assert result["correct_tasks"] == 15
    assert result["accuracy"] == 15 / 16
    assert result["strict_format_rate"] == 1.0
    assert not result["missing_task_ids"]


def test_quality_summary_compares_answers_to_baseline() -> None:
    baseline = {task.task_id: task.expected for task in QUALITY_TASKS}
    result = summarize_quality_records(
        _records(wrong_task="arithmetic-add"),
        baseline_answers=baseline,
    )
    comparison = result["baseline_comparison"]
    assert comparison["answer_matches"] == 15
    assert comparison["mismatch_task_ids"] == ["arithmetic-add"]
