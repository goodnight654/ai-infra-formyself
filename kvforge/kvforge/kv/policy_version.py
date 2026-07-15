"""Durable policy version, weight identity, and vLLM cache-salt management."""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable


@dataclass(frozen=True)
class PolicyState:
    policy_version: int
    weight_hash: str
    cache_salt: str
    last_sync_step: int
    updated_at_utc: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def hash_weight_files(paths: Iterable[Path], chunk_bytes: int = 8 * 1024**2) -> str:
    digest = hashlib.sha256()
    found = False
    for path in sorted(Path(value) for value in paths):
        if not path.is_file():
            continue
        found = True
        digest.update(path.name.encode("utf-8"))
        with path.open("rb") as handle:
            while chunk := handle.read(chunk_bytes):
                digest.update(chunk)
    if not found:
        raise FileNotFoundError("no weight files were found")
    return digest.hexdigest()


class PolicyVersionManager:
    def __init__(self, state_path: Path, initial_weight_hash: str = "bootstrap") -> None:
        self.state_path = Path(state_path)
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        if self.state_path.is_file():
            payload = json.loads(self.state_path.read_text(encoding="utf-8"))
            self._state = PolicyState(**payload)
        else:
            self._state = self._build_state(0, initial_weight_hash, 0)
            self._persist()

    @staticmethod
    def _salt(version: int, weight_hash: str) -> str:
        normalized = hashlib.sha256(weight_hash.encode("utf-8")).hexdigest()[:16]
        return f"kvforge-policy-{version}-{normalized}"

    @classmethod
    def _build_state(cls, version: int, weight_hash: str, sync_step: int) -> PolicyState:
        if version < 0 or sync_step < 0:
            raise ValueError("version and sync step must be non-negative")
        if not weight_hash:
            raise ValueError("weight_hash must be non-empty")
        return PolicyState(
            policy_version=version,
            weight_hash=weight_hash,
            cache_salt=cls._salt(version, weight_hash),
            last_sync_step=sync_step,
            updated_at_utc=datetime.now(timezone.utc).isoformat(),
        )

    @property
    def state(self) -> PolicyState:
        return self._state

    def update(self, *, weight_hash: str, last_sync_step: int) -> PolicyState:
        return self.commit(
            self.preview(weight_hash=weight_hash, last_sync_step=last_sync_step)
        )

    def preview(self, *, weight_hash: str, last_sync_step: int) -> PolicyState:
        """Build the next state without making it visible or durable."""

        if last_sync_step < self._state.last_sync_step:
            raise ValueError("last_sync_step cannot move backwards")
        return self._build_state(
            self._state.policy_version + 1,
            weight_hash,
            last_sync_step,
        )

    def commit(self, state: PolicyState) -> PolicyState:
        """Atomically publish a previously previewed direct successor state."""

        if state.policy_version != self._state.policy_version + 1:
            raise ValueError("committed policy must be the direct successor")
        if state.last_sync_step < self._state.last_sync_step:
            raise ValueError("last_sync_step cannot move backwards")
        expected_salt = self._salt(state.policy_version, state.weight_hash)
        if state.cache_salt != expected_salt:
            raise ValueError("policy state cache_salt does not match version and weight_hash")
        self._state = state
        self._persist()
        return self._state

    def restore(self, state: PolicyState | dict[str, Any]) -> PolicyState:
        """Restore an audited state during checkpoint resume or failed-sync rollback."""

        restored = state if isinstance(state, PolicyState) else PolicyState(**state)
        expected_salt = self._salt(restored.policy_version, restored.weight_hash)
        if restored.cache_salt != expected_salt:
            raise ValueError("policy state cache_salt does not match version and weight_hash")
        self._state = restored
        self._persist()
        return self._state

    def route_key(self, prefix_tokens: Iterable[int]) -> str:
        digest = hashlib.sha256()
        digest.update(str(self._state.policy_version).encode("ascii"))
        digest.update(b"\0")
        digest.update(self._state.weight_hash.encode("utf-8"))
        for token in prefix_tokens:
            digest.update(int(token).to_bytes(8, "little", signed=True))
        return digest.hexdigest()

    def _persist(self) -> None:
        temporary = self.state_path.with_suffix(self.state_path.suffix + ".tmp")
        temporary.write_text(
            json.dumps(self._state.to_dict(), indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        os.replace(temporary, self.state_path)
