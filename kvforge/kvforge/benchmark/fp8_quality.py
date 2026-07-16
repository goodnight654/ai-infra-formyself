"""Full BF16/FP8 KV quality gate: output, logprob, PPL, math, retrieval."""

from __future__ import annotations

import hashlib
import json
import math
import statistics
from pathlib import Path
from typing import Any

from kvforge.rl.rewards import extract_answer
from kvforge.rl.rollout_manager import _json_request
from kvforge.runtime.config import RuntimeConfig


QUALITY_THRESHOLDS = {
    "fixed_seed_text_exact_match_min": 0.50,
    "fixed_seed_token_exact_match_min": 0.50,
    "aligned_mean_abs_logprob_delta_max": 0.50,
    "aligned_max_abs_logprob_delta_max": 3.00,
    "perplexity_relative_increase_max": 0.10,
    "math_exact_match_absolute_drop_max": 0.125,
    "retrieval_accuracy_absolute_drop_max": 1 / 12,
    "retrieval_accuracy_min": 0.75,
}


def _endpoint(config: RuntimeConfig) -> str:
    return f"http://{config.serve.host}:{config.serve.port}"


def _completion(config: RuntimeConfig, payload: dict[str, Any]) -> tuple[dict[str, Any], float]:
    body, latency = _json_request(
        "POST",
        f"{_endpoint(config)}/v1/completions",
        {"model": config.model.served_name, **payload},
        config.benchmark.request_timeout_sec,
    )
    if not isinstance(body, dict):
        raise RuntimeError("completion response is not a JSON object")
    return body, latency


def _selected_logprobs(choice: dict[str, Any]) -> list[float | None]:
    logprobs = choice.get("logprobs") or {}
    return [
        None if value is None else float(value)
        for value in (logprobs.get("token_logprobs") or [])
    ]


def run_math_generation_probe(
    config: RuntimeConfig, math_path: Path
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for index, line in enumerate(math_path.read_text(encoding="utf-8").splitlines()):
        if not line.strip():
            continue
        example = json.loads(line)
        body, latency = _completion(
            config,
            {
                "prompt": example["prompt"],
                "max_tokens": 24,
                "temperature": 0.0,
                "top_p": 1.0,
                "seed": config.benchmark.seed + index,
                "logprobs": 1,
                "return_token_ids": True,
            },
        )
        choice = body["choices"][0]
        text = str(choice["text"])
        rows.append(
            {
                "index": index,
                "prompt_sha256": hashlib.sha256(
                    example["prompt"].encode("utf-8")
                ).hexdigest(),
                "reference": example["reference"],
                "text": text,
                "token_ids": [int(value) for value in (choice.get("token_ids") or [])],
                "token_logprobs": _selected_logprobs(choice),
                "exact_answer": extract_answer(text)
                == extract_answer(example["reference"]),
                "latency_s": latency,
                "seed": config.benchmark.seed + index,
            }
        )
    return rows


def run_perplexity_probe(
    config: RuntimeConfig, corpus_path: Path
) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    all_logprobs: list[float] = []
    for index, line in enumerate(corpus_path.read_text(encoding="utf-8").splitlines()):
        if not line.strip():
            continue
        example = json.loads(line)
        text = str(example["text"])
        body, latency = _completion(
            config,
            {
                "prompt": text,
                "max_tokens": 0,
                "echo": True,
                "temperature": 0.0,
                "seed": config.benchmark.seed,
                "logprobs": 1,
                "prompt_logprobs": 1,
                "return_token_ids": True,
            },
        )
        choice = body["choices"][0]
        values = [
            value
            for value in _selected_logprobs(choice)
            if value is not None and math.isfinite(value)
        ]
        if not values:
            raise RuntimeError(f"perplexity row {index} returned no prompt logprobs")
        all_logprobs.extend(values)
        rows.append(
            {
                "index": index,
                "text_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
                "token_count_with_logprob": len(values),
                "mean_logprob": statistics.fmean(values),
                "negative_log_likelihood": -sum(values),
                "perplexity": math.exp(-statistics.fmean(values)),
                "prompt_token_ids": [
                    int(value) for value in (choice.get("prompt_token_ids") or [])
                ],
                "token_logprobs": _selected_logprobs(choice),
                "latency_s": latency,
            }
        )
    return {
        "documents": len(rows),
        "tokens_with_logprob": len(all_logprobs),
        "mean_logprob": statistics.fmean(all_logprobs),
        "negative_log_likelihood": -sum(all_logprobs),
        "perplexity": math.exp(-statistics.fmean(all_logprobs)),
        "rows": rows,
    }


def build_retrieval_cases(
    tokenizer: Any,
    *,
    context_lengths: tuple[int, ...] = (2048, 8192, 16384),
    depths: tuple[float, ...] = (0.25, 0.50, 0.75, 1.00),
) -> list[dict[str, Any]]:
    instruction = tokenizer.encode(
        "You are a precise retrieval system. Read the entire record and answer the final question using only the secret code.\n",
        add_special_tokens=False,
    )
    filler_unit = tokenizer.encode(
        "Ordinary record: the weather station reports stable conditions. This line contains no secret code.\n",
        add_special_tokens=False,
    )
    cases: list[dict[str, Any]] = []
    for context_len in context_lengths:
        for depth_index, depth in enumerate(depths):
            code = f"K{context_len // 1024:02d}D{depth_index + 1}X"
            needle = tokenizer.encode(
                f"CRITICAL FACT: the one and only secret code is {code}. Remember it exactly.\n",
                add_special_tokens=False,
            )
            question = tokenizer.encode(
                "\nQuestion: What is the one and only secret code? Output the code alone.\nAnswer:",
                add_special_tokens=False,
            )
            filler_budget = context_len - len(instruction) - len(needle) - len(question)
            if filler_budget <= 0:
                raise ValueError(f"context length too small: {context_len}")
            filler = (filler_unit * (filler_budget // len(filler_unit) + 1))[
                :filler_budget
            ]
            insertion = min(filler_budget, int(round(filler_budget * depth)))
            prompt_tokens = [
                *instruction,
                *filler[:insertion],
                *needle,
                *filler[insertion:],
                *question,
            ]
            assert len(prompt_tokens) == context_len
            cases.append(
                {
                    "context_len": context_len,
                    "depth": depth,
                    "code": code,
                    "prompt_tokens": prompt_tokens,
                    "prompt_sha256": hashlib.sha256(
                        b"".join(int(value).to_bytes(4, "little") for value in prompt_tokens)
                    ).hexdigest(),
                }
            )
    return cases


def run_retrieval_probe(
    config: RuntimeConfig, tokenizer: Any
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for index, case in enumerate(build_retrieval_cases(tokenizer)):
        body, latency = _completion(
            config,
            {
                "prompt": case["prompt_tokens"],
                "max_tokens": 12,
                "temperature": 0.0,
                "top_p": 1.0,
                "seed": config.benchmark.seed + index,
            },
        )
        text = str(body["choices"][0]["text"])
        rows.append(
            {
                "index": index,
                "context_len": case["context_len"],
                "depth": case["depth"],
                "code": case["code"],
                "prompt_sha256": case["prompt_sha256"],
                "text": text,
                "correct": case["code"].lower() in text.lower(),
                "latency_s": latency,
            }
        )
    return rows


def run_fp8_quality_suite(
    config: RuntimeConfig,
    root: Path,
) -> dict[str, Any]:
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        config.model.tokenizer_path or config.model.path,
        local_files_only=True,
    )
    math_rows = run_math_generation_probe(config, root / "data/rl/math_grpo.jsonl")
    perplexity = run_perplexity_probe(
        config, root / "data/quality/perplexity_corpus.jsonl"
    )
    retrieval_rows = run_retrieval_probe(config, tokenizer)
    return {
        "variant": config.name,
        "config": config.to_dict(),
        "fixed_sampling": {
            "seed_base": config.benchmark.seed,
            "temperature": 0.0,
            "top_p": 1.0,
        },
        "math_generation": {
            "prompts": len(math_rows),
            "exact_match_accuracy": statistics.fmean(
                float(row["exact_answer"]) for row in math_rows
            ),
            "rows": math_rows,
        },
        "perplexity": perplexity,
        "retrieval": {
            "cases": len(retrieval_rows),
            "accuracy": statistics.fmean(
                float(row["correct"]) for row in retrieval_rows
            ),
            "accuracy_by_context": {
                str(context_len): statistics.fmean(
                    float(row["correct"])
                    for row in retrieval_rows
                    if row["context_len"] == context_len
                )
                for context_len in (2048, 8192, 16384)
            },
            "rows": retrieval_rows,
        },
    }


def compare_fp8_quality(
    baseline: dict[str, Any], candidate: dict[str, Any]
) -> dict[str, Any]:
    base_math = baseline["math_generation"]["rows"]
    candidate_math = candidate["math_generation"]["rows"]
    text_matches = [
        left["text"] == right["text"]
        for left, right in zip(base_math, candidate_math)
    ]
    token_matches = [
        left["token_ids"] == right["token_ids"]
        for left, right in zip(base_math, candidate_math)
    ]
    generation_deltas: list[float] = []
    aligned_generation_prompts = 0
    for left, right, aligned in zip(base_math, candidate_math, token_matches):
        if not aligned:
            continue
        pairs = [
            (float(a), float(b))
            for a, b in zip(left["token_logprobs"], right["token_logprobs"])
            if a is not None
            and b is not None
            and math.isfinite(float(a))
            and math.isfinite(float(b))
        ]
        if pairs:
            aligned_generation_prompts += 1
            generation_deltas.extend(abs(a - b) for a, b in pairs)

    teacher_forced_deltas: list[float] = []
    aligned_corpus_documents = 0
    for left, right in zip(
        baseline["perplexity"]["rows"], candidate["perplexity"]["rows"]
    ):
        if left["prompt_token_ids"] != right["prompt_token_ids"]:
            continue
        pairs = [
            (float(a), float(b))
            for a, b in zip(left["token_logprobs"], right["token_logprobs"])
            if a is not None
            and b is not None
            and math.isfinite(float(a))
            and math.isfinite(float(b))
        ]
        if pairs:
            aligned_corpus_documents += 1
            teacher_forced_deltas.extend(abs(a - b) for a, b in pairs)

    base_ppl = float(baseline["perplexity"]["perplexity"])
    candidate_ppl = float(candidate["perplexity"]["perplexity"])
    base_math_accuracy = float(baseline["math_generation"]["exact_match_accuracy"])
    candidate_math_accuracy = float(
        candidate["math_generation"]["exact_match_accuracy"]
    )
    base_retrieval = float(baseline["retrieval"]["accuracy"])
    candidate_retrieval = float(candidate["retrieval"]["accuracy"])
    metrics = {
        "fixed_seed_text_exact_match_rate": statistics.fmean(
            float(value) for value in text_matches
        ),
        "fixed_seed_token_exact_match_rate": statistics.fmean(
            float(value) for value in token_matches
        ),
        "aligned_generation_logprob_prompts": aligned_generation_prompts,
        "mean_absolute_generation_logprob_delta_on_aligned_tokens": (
            statistics.fmean(generation_deltas) if generation_deltas else None
        ),
        "max_absolute_generation_logprob_delta_on_aligned_tokens": (
            max(generation_deltas) if generation_deltas else None
        ),
        "aligned_teacher_forced_corpus_documents": aligned_corpus_documents,
        "mean_absolute_logprob_delta_on_aligned_tokens": (
            statistics.fmean(teacher_forced_deltas)
            if teacher_forced_deltas
            else None
        ),
        "max_absolute_logprob_delta_on_aligned_tokens": (
            max(teacher_forced_deltas) if teacher_forced_deltas else None
        ),
        "baseline_perplexity": base_ppl,
        "candidate_perplexity": candidate_ppl,
        "perplexity_relative_increase": (candidate_ppl - base_ppl) / base_ppl,
        "baseline_math_exact_match": base_math_accuracy,
        "candidate_math_exact_match": candidate_math_accuracy,
        "math_exact_match_absolute_drop": base_math_accuracy - candidate_math_accuracy,
        "baseline_retrieval_accuracy": base_retrieval,
        "candidate_retrieval_accuracy": candidate_retrieval,
        "retrieval_accuracy_absolute_drop": base_retrieval - candidate_retrieval,
    }
    thresholds = QUALITY_THRESHOLDS
    gates = {
        "fixed_seed_text": metrics["fixed_seed_text_exact_match_rate"]
        >= thresholds["fixed_seed_text_exact_match_min"],
        "fixed_seed_tokens": metrics["fixed_seed_token_exact_match_rate"]
        >= thresholds["fixed_seed_token_exact_match_min"],
        "aligned_logprob_coverage": aligned_corpus_documents
        == baseline["perplexity"]["documents"],
        "mean_logprob_delta": metrics[
            "mean_absolute_logprob_delta_on_aligned_tokens"
        ]
        is not None
        and metrics["mean_absolute_logprob_delta_on_aligned_tokens"]
        <= thresholds["aligned_mean_abs_logprob_delta_max"],
        "max_logprob_delta": metrics[
            "max_absolute_logprob_delta_on_aligned_tokens"
        ]
        is not None
        and metrics["max_absolute_logprob_delta_on_aligned_tokens"]
        <= thresholds["aligned_max_abs_logprob_delta_max"],
        "perplexity": metrics["perplexity_relative_increase"]
        <= thresholds["perplexity_relative_increase_max"],
        "math_exact": metrics["math_exact_match_absolute_drop"]
        <= thresholds["math_exact_match_absolute_drop_max"],
        "retrieval_relative": metrics["retrieval_accuracy_absolute_drop"]
        <= thresholds["retrieval_accuracy_absolute_drop_max"],
        "retrieval_absolute": candidate_retrieval
        >= thresholds["retrieval_accuracy_min"],
    }
    return {
        "candidate": candidate["variant"],
        "metrics": metrics,
        "thresholds": thresholds,
        "gates": gates,
        "pass": all(gates.values()),
    }
