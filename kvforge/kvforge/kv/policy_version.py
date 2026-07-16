"""Durable policy version, weight identity, and vLLM cache-salt management."""

from __future__ import annotations

import hashlib
import json
import os
import uuid
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from fcntl import LOCK_EX, LOCK_SH, LOCK_UN, flock
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator


class PolicyConflictError(RuntimeError):
    """A candidate was built from a state that is no longer current."""


class WeightHashMismatchError(RuntimeError):
    """The physical receiver weights do not match the candidate policy."""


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
    """Linearizable file-backed policy state for one or more local processes.

    The JSON file remains the public state artifact. A sibling advisory lock
    serializes writers and gives readers one linearization point. Commits use
    a unique, fsync'd temporary file followed by ``os.replace`` and a directory
    fsync, so a process crash exposes either the complete old state or the
    complete new state, never a partially written JSON document.
    """

    def __init__(
        self,
        state_path: Path,
        initial_weight_hash: str = "bootstrap",
        *,
        fault_injector: Callable[[str, PolicyState, Path], None] | None = None,
    ) -> None:
        self.state_path = Path(state_path)
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        self.lock_path = self.state_path.with_suffix(self.state_path.suffix + ".lock")
        self._fault_injector = fault_injector
        with self._locked(exclusive=True):
            if self.state_path.is_file():
                self._state = self._read_state_locked()
            else:
                self._state = self._build_state(0, initial_weight_hash, 0)
                self._persist_locked(self._state)
            self._remove_orphan_temps_locked()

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

    @contextmanager
    def _locked(self, *, exclusive: bool) -> Iterator[None]:
        with self.lock_path.open("a+b") as handle:
            flock(handle.fileno(), LOCK_EX if exclusive else LOCK_SH)
            try:
                yield
            finally:
                flock(handle.fileno(), LOCK_UN)

    @classmethod
    def _validate_state(cls, state: PolicyState) -> PolicyState:
        if isinstance(state.policy_version, bool) or not isinstance(state.policy_version, int):
            raise ValueError("policy_version must be an integer")
        if isinstance(state.last_sync_step, bool) or not isinstance(state.last_sync_step, int):
            raise ValueError("last_sync_step must be an integer")
        if state.policy_version < 0 or state.last_sync_step < 0:
            raise ValueError("version and sync step must be non-negative")
        if not state.weight_hash:
            raise ValueError("weight_hash must be non-empty")
        expected_salt = cls._salt(state.policy_version, state.weight_hash)
        if state.cache_salt != expected_salt:
            raise ValueError("policy state cache_salt does not match version and weight_hash")
        datetime.fromisoformat(state.updated_at_utc)
        return state

    def _read_state_locked(self) -> PolicyState:
        payload = json.loads(self.state_path.read_text(encoding="utf-8"))
        if not isinstance(payload, dict):
            raise ValueError("policy state must be a JSON object")
        return self._validate_state(PolicyState(**payload))

    def refresh(self) -> PolicyState:
        """Read the latest complete state under the shared reader lock."""

        with self._locked(exclusive=False):
            self._state = self._read_state_locked()
        return self._state

    def recover(self) -> PolicyState:
        """Validate the primary state and remove crash-left temporary files."""

        with self._locked(exclusive=True):
            self._state = self._read_state_locked()
            self._remove_orphan_temps_locked()
        return self._state

    def update(self, *, weight_hash: str, last_sync_step: int) -> PolicyState:
        return self.commit(
            self.preview(weight_hash=weight_hash, last_sync_step=last_sync_step),
            observed_weight_hash=weight_hash,
        )

    def preview(self, *, weight_hash: str, last_sync_step: int) -> PolicyState:
        """Build the next state without making it visible or durable."""

        current = self.refresh()
        if last_sync_step < current.last_sync_step:
            raise ValueError("last_sync_step cannot move backwards")
        return self._build_state(
            current.policy_version + 1,
            weight_hash,
            last_sync_step,
        )

    def commit(
        self,
        state: PolicyState,
        *,
        observed_weight_hash: str | None = None,
    ) -> PolicyState:
        """Publish a verified direct successor at the atomic replace point.

        ``observed_weight_hash`` is the hash read back from the physical
        receiver after weight transfer. When supplied it must match the hash
        embedded in the logical candidate before the version can become
        visible.
        """

        self._validate_state(state)
        if observed_weight_hash is not None and observed_weight_hash != state.weight_hash:
            raise WeightHashMismatchError(
                "receiver weight hash mismatch: "
                f"expected {state.weight_hash}, got {observed_weight_hash}"
            )
        with self._locked(exclusive=True):
            current = self._read_state_locked()
            if state.policy_version != current.policy_version + 1:
                self._state = current
                raise PolicyConflictError(
                    "committed policy must be the direct successor of the durable state: "
                    f"candidate={state.policy_version}, durable={current.policy_version}"
                )
            if state.last_sync_step < current.last_sync_step:
                self._state = current
                raise ValueError("last_sync_step cannot move backwards")
            self._persist_locked(state)
            self._state = state
        return self._state

    def restore(self, state: PolicyState | dict[str, Any]) -> PolicyState:
        """Restore an audited state during checkpoint resume or failed-sync rollback."""

        restored = state if isinstance(state, PolicyState) else PolicyState(**state)
        self._validate_state(restored)
        with self._locked(exclusive=True):
            self._persist_locked(restored)
            self._state = restored
        return self._state

    def route_key(self, prefix_tokens: Iterable[int]) -> str:
        digest = hashlib.sha256()
        digest.update(str(self._state.policy_version).encode("ascii"))
        digest.update(b"\0")
        digest.update(self._state.weight_hash.encode("utf-8"))
        for token in prefix_tokens:
            digest.update(int(token).to_bytes(8, "little", signed=True))
        return digest.hexdigest()

    def _temporary_path(self) -> Path:
        return self.state_path.parent / (
            f".{self.state_path.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp"
        )

    def _fault(self, phase: str, state: PolicyState, temporary: Path) -> None:
        if self._fault_injector is not None:
            self._fault_injector(phase, state, temporary)

    def _persist_locked(self, state: PolicyState) -> None:
        temporary = self._temporary_path()
        payload = json.dumps(state.to_dict(), indent=2, ensure_ascii=False) + "\n"
        try:
            with temporary.open("x", encoding="utf-8") as handle:
                handle.write(payload)
                handle.flush()
                os.fsync(handle.fileno())
            self._fault("after_temp_fsync", state, temporary)
            os.replace(temporary, self.state_path)
            self._fault("after_replace", state, temporary)
            directory_fd = os.open(self.state_path.parent, os.O_RDONLY | os.O_DIRECTORY)
            try:
                os.fsync(directory_fd)
            finally:
                os.close(directory_fd)
            self._fault("after_directory_fsync", state, temporary)
        finally:
            temporary.unlink(missing_ok=True)

    def _remove_orphan_temps_locked(self) -> None:
        patterns = [
            f".{self.state_path.name}.*.tmp",
            self.state_path.name + ".tmp",
        ]
        for pattern in patterns:
            for path in self.state_path.parent.glob(pattern):
                path.unlink(missing_ok=True)
