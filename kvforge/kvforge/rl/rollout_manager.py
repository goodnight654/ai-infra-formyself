"""Transformers and OpenAI-compatible vLLM rollout backends."""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from typing import Any, Protocol


@dataclass(frozen=True)
class Rollout:
    prompt_index: int
    generation_index: int
    prompt: str
    completion: str
    completion_tokens: int
    latency_s: float
    backend: str
    token_ids: tuple[int, ...] = ()
    token_log_probs: tuple[float, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class RolloutBackend(Protocol):
    def generate(
        self,
        prompts: list[str],
        *,
        num_generations: int,
        max_tokens: int,
        temperature: float,
        top_p: float,
        seed: int,
        cache_salt: str,
    ) -> list[Rollout]: ...


def _json_request(
    method: str,
    url: str,
    payload: dict[str, Any] | None,
    timeout: float,
) -> tuple[Any, float]:
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(
        url,
        data=data,
        method=method,
        headers={"Content-Type": "application/json"},
    )
    started = time.perf_counter()
    # The lab shell may export corporate HTTP proxies that incorrectly capture
    # loopback traffic. The vLLM control/data plane is intentionally local, so
    # bypass proxy discovery rather than relying on a mutable NO_PROXY value.
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(request, timeout=timeout) as response:
            body = response.read()
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"{method} {url} failed with HTTP {exc.code}: {body}") from exc
    if not body:
        parsed: Any = None
    else:
        text = body.decode("utf-8")
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError:
            # vLLM's dynamic LoRA endpoints intentionally return plain-text
            # success messages, while its data and control APIs return JSON.
            parsed = text
    return parsed, time.perf_counter() - started


class VLLMRolloutBackend:
    def __init__(self, base_url: str, model: str, timeout: float = 300.0) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout = timeout

    def generate(
        self,
        prompts: list[str],
        *,
        num_generations: int,
        max_tokens: int,
        temperature: float,
        top_p: float,
        seed: int,
        cache_salt: str,
    ) -> list[Rollout]:
        def generate_prompt(item: tuple[int, str]) -> list[Rollout]:
            prompt_index, prompt = item
            payload = {
                "model": self.model,
                "prompt": prompt,
                "n": num_generations,
                "max_tokens": max_tokens,
                "temperature": temperature,
                "top_p": top_p,
                "seed": seed + prompt_index,
                "cache_salt": cache_salt,
                "return_token_ids": True,
                # The generated-token log probabilities are the behavior
                # policy evidence required when a rollout is consumed after
                # the trainer has advanced to a newer policy version.
                "logprobs": 1,
            }
            body, latency = _json_request(
                "POST", f"{self.base_url}/v1/completions", payload, self.timeout
            )
            choices = sorted(body["choices"], key=lambda item: int(item["index"]))
            if len(choices) != num_generations:
                raise RuntimeError(
                    f"vLLM returned {len(choices)} choices, expected {num_generations}"
                )
            per_choice_latency = latency / len(choices)
            prompt_output: list[Rollout] = []
            for generation_index, choice in enumerate(choices):
                token_ids = choice.get("token_ids") or []
                logprobs = (choice.get("logprobs") or {}).get("token_logprobs") or []
                if len(logprobs) != len(token_ids) or any(value is None for value in logprobs):
                    raise RuntimeError(
                        "vLLM must return one finite behavior log-probability per generated token"
                    )
                prompt_output.append(
                    Rollout(
                        prompt_index=prompt_index,
                        generation_index=generation_index,
                        prompt=prompt,
                        completion=str(choice["text"]),
                        completion_tokens=len(token_ids),
                        latency_s=per_choice_latency,
                        backend="vllm",
                        token_ids=tuple(int(token_id) for token_id in token_ids),
                        token_log_probs=tuple(float(value) for value in logprobs),
                    )
                )
            return prompt_output

        # One OpenAI request contains the G completions for one GRPO group.
        # Submit different prompt groups concurrently so vLLM can continuously
        # batch their prefill/decode work instead of seeing a serialized client.
        with ThreadPoolExecutor(max_workers=min(len(prompts), 16) or 1) as executor:
            per_prompt = list(executor.map(generate_prompt, enumerate(prompts)))
        output = [rollout for group in per_prompt for rollout in group]
        return output


class TransformersRolloutBackend:
    def __init__(self, model: Any, tokenizer: Any, device: Any) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.device = device

    def generate(
        self,
        prompts: list[str],
        *,
        num_generations: int,
        max_tokens: int,
        temperature: float,
        top_p: float,
        seed: int,
        cache_salt: str,
    ) -> list[Rollout]:
        del cache_salt
        import torch

        output: list[Rollout] = []
        for prompt_index, prompt in enumerate(prompts):
            inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)
            started = time.perf_counter()
            device_index = (
                self.device.index
                if getattr(self.device, "index", None) is not None
                else torch.cuda.current_device()
            )
            # Transformers 5.13 no longer accepts `generator=` as a model kwarg.
            # Fork CPU/CUDA RNG state around each prompt to preserve deterministic
            # sampling without mutating the trainer's global RNG stream.
            with torch.random.fork_rng(devices=[device_index]), torch.no_grad():
                prompt_seed = seed + prompt_index
                torch.manual_seed(prompt_seed)
                torch.cuda.manual_seed(prompt_seed)
                sequences = self.model.generate(
                    **inputs,
                    do_sample=temperature > 0,
                    temperature=max(temperature, 1e-6),
                    top_p=top_p,
                    max_new_tokens=max_tokens,
                    num_return_sequences=num_generations,
                    pad_token_id=self.tokenizer.pad_token_id,
                )
            torch.cuda.synchronize(self.device)
            latency = time.perf_counter() - started
            prompt_tokens = int(inputs["input_ids"].shape[1])
            for generation_index, sequence in enumerate(sequences):
                completion_ids = sequence[prompt_tokens:]
                output.append(
                    Rollout(
                        prompt_index=prompt_index,
                        generation_index=generation_index,
                        prompt=prompt,
                        completion=self.tokenizer.decode(completion_ids, skip_special_tokens=True),
                        completion_tokens=int(completion_ids.numel()),
                        latency_s=latency / num_generations,
                        backend="transformers",
                        token_ids=tuple(int(token_id) for token_id in completion_ids.tolist()),
                    )
                )
        return output


__all__ = [
    "Rollout",
    "TransformersRolloutBackend",
    "VLLMRolloutBackend",
    "_json_request",
]
