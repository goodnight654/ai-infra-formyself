"""Closed-answer quality suite for the G08 speculative-decoding experiment."""

from __future__ import annotations

import asyncio
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from kvforge.runtime.config import RuntimeConfig


@dataclass(frozen=True)
class QualityTask:
    task_id: str
    question: str
    options: tuple[str, str, str, str]
    expected: str


QUALITY_TASKS = (
    QualityTask("arithmetic-add", "What is 7 + 5?", ("10", "11", "12", "13"), "C"),
    QualityTask("arithmetic-multiply", "What is 9 × 6?", ("45", "54", "63", "72"), "B"),
    QualityTask("arithmetic-subtract", "What is 100 - 37?", ("57", "67", "73", "63"), "D"),
    QualityTask("arithmetic-divide", "What is 81 ÷ 9?", ("9", "8", "7", "6"), "A"),
    QualityTask(
        "number-sequence",
        "Which number comes next: 2, 4, 6, 8, ...?",
        ("9", "10", "11", "12"),
        "B",
    ),
    QualityTask(
        "capital-france",
        "What is the capital of France?",
        ("Rome", "Madrid", "Paris", "Berlin"),
        "C",
    ),
    QualityTask(
        "water-freezing",
        "At standard pressure, at which Celsius temperature does water freeze?",
        ("100", "0", "32", "-100"),
        "B",
    ),
    QualityTask(
        "english-synonym",
        "Which word is closest in meaning to 'huge'?",
        ("enormous", "tiny", "silent", "early"),
        "A",
    ),
    QualityTask(
        "odd-number",
        "Which number is odd?",
        ("2", "4", "8", "7"),
        "D",
    ),
    QualityTask(
        "logic-syllogism",
        "All cats are mammals. Mimi is a cat. Is Mimi a mammal?",
        ("yes", "no", "unknown", "both yes and no"),
        "A",
    ),
    QualityTask("chinese-add", "15 加 27 等于多少？", ("32", "40", "42", "52"), "C"),
    QualityTask(
        "chinese-season",
        "春、夏、秋之后是哪一个季节？",
        ("春", "夏", "秋", "冬"),
        "D",
    ),
    QualityTask(
        "binary-conversion",
        "What is binary 1010 in decimal?",
        ("8", "10", "12", "14"),
        "B",
    ),
    QualityTask(
        "python-length",
        "In Python, what is len('kvforge')?",
        ("7", "6", "8", "9"),
        "A",
    ),
    QualityTask(
        "list-maximum",
        "What is the maximum value in [3, 9, 4]?",
        ("3", "4", "9", "16"),
        "C",
    ),
    QualityTask(
        "boolean-and",
        "What is True AND False?",
        ("True", "both", "unknown", "False"),
        "D",
    ),
)


def summarize_quality_records(
    records: list[dict[str, Any]],
    *,
    baseline_answers: dict[str, str | None] | None = None,
) -> dict[str, Any]:
    expected_ids = {task.task_id for task in QUALITY_TASKS}
    actual_ids = {str(record["task_id"]) for record in records}
    successful = [record for record in records if record["status"] == "ok"]
    correct = [record for record in successful if record["correct"]]
    formatted = [record for record in successful if record["answer"] is not None]
    answers = {str(record["task_id"]): record.get("answer") for record in records}
    comparison = None
    if baseline_answers is not None:
        common = sorted(set(answers) & set(baseline_answers))
        matches = sum(answers[task_id] == baseline_answers[task_id] for task_id in common)
        comparison = {
            "compared_tasks": len(common),
            "answer_matches": matches,
            "answer_match_rate": matches / len(common) if common else None,
            "mismatch_task_ids": [
                task_id
                for task_id in common
                if answers[task_id] != baseline_answers[task_id]
            ],
        }
    return {
        "task_count": len(records),
        "expected_task_count": len(QUALITY_TASKS),
        "successful_tasks": len(successful),
        "correct_tasks": len(correct),
        "accuracy": len(correct) / len(records) if records else None,
        "strict_format_tasks": len(formatted),
        "strict_format_rate": len(formatted) / len(records) if records else None,
        "missing_task_ids": sorted(expected_ids - actual_ids),
        "unexpected_task_ids": sorted(actual_ids - expected_ids),
        "answers": answers,
        "baseline_comparison": comparison,
        "errors": sorted(
            {str(record["error"]) for record in records if record.get("error")}
        ),
    }


async def _one_quality_task(
    session: Any,
    semaphore: asyncio.Semaphore,
    *,
    endpoint: str,
    model: str,
    task: QualityTask,
) -> dict[str, Any]:
    options = "\n".join(
        f"{letter}. {option}"
        for letter, option in zip("ABCD", task.options, strict=True)
    )
    payload = {
        "model": model,
        "messages": [
            {
                "role": "system",
                "content": (
                    "You are taking a multiple-choice test. Reply with exactly one "
                    "uppercase letter: A, B, C, or D. Do not explain."
                ),
            },
            {"role": "user", "content": f"{task.question}\n{options}"},
        ],
        "max_tokens": 4,
        "temperature": 0.0,
        "seed": 0,
    }
    async with semaphore:
        started = time.perf_counter()
        try:
            async with session.post(
                f"{endpoint.rstrip('/')}/v1/chat/completions",
                json=payload,
            ) as response:
                body = await response.text()
                if response.status != 200:
                    raise RuntimeError(f"HTTP {response.status}: {body[:1000]}")
                parsed = json.loads(body)
                raw = str(parsed["choices"][0]["message"]["content"])
                stripped = raw.strip().upper()
                answer = stripped if stripped in {"A", "B", "C", "D"} else None
                return {
                    "task_id": task.task_id,
                    "question": task.question,
                    "options": dict(zip("ABCD", task.options, strict=True)),
                    "expected": task.expected,
                    "raw_output": raw,
                    "answer": answer,
                    "correct": answer == task.expected,
                    "latency_ms": (time.perf_counter() - started) * 1000,
                    "status": "ok",
                    "error": "",
                }
        except Exception as exc:
            return {
                "task_id": task.task_id,
                "question": task.question,
                "options": dict(zip("ABCD", task.options, strict=True)),
                "expected": task.expected,
                "raw_output": "",
                "answer": None,
                "correct": False,
                "latency_ms": (time.perf_counter() - started) * 1000,
                "status": "error",
                "error": f"{type(exc).__name__}: {exc}",
            }


async def run_speculative_quality_suite(
    config: RuntimeConfig,
    output: Path,
    *,
    concurrency: int = 8,
    baseline_answers: dict[str, str | None] | None = None,
) -> dict[str, Any]:
    import aiohttp

    endpoint = f"http://{config.serve.host}:{config.serve.port}"
    timeout = aiohttp.ClientTimeout(total=config.benchmark.request_timeout_sec)
    semaphore = asyncio.Semaphore(concurrency)
    async with aiohttp.ClientSession(timeout=timeout) as session:
        records = await asyncio.gather(
            *[
                _one_quality_task(
                    session,
                    semaphore,
                    endpoint=endpoint,
                    model=config.model.served_name,
                    task=task,
                )
                for task in QUALITY_TASKS
            ]
        )
    result = {
        "schema_version": 1,
        "endpoint": endpoint,
        "concurrency": concurrency,
        "records": records,
        **summarize_quality_records(records, baseline_answers=baseline_answers),
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(result, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    result["artifact"] = str(output)
    output.write_text(
        json.dumps(result, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return result
