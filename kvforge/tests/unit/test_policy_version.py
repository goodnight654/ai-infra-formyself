from __future__ import annotations

import json
from pathlib import Path

import pytest

from kvforge.kv.policy_version import PolicyVersionManager, hash_weight_files


def test_policy_state_persists_and_salts_route_keys(tmp_path: Path) -> None:
    path = tmp_path / "policy.json"
    manager = PolicyVersionManager(path, initial_weight_hash="weights-v0")
    old_state = manager.state
    old_key = manager.route_key([1, 2, 3])

    updated = manager.update(weight_hash="weights-v1", last_sync_step=10)
    new_key = manager.route_key([1, 2, 3])

    assert updated.policy_version == old_state.policy_version + 1
    assert updated.cache_salt != old_state.cache_salt
    assert new_key != old_key
    assert PolicyVersionManager(path).state == updated


def test_policy_sync_step_cannot_move_backwards(tmp_path: Path) -> None:
    manager = PolicyVersionManager(tmp_path / "policy.json")
    manager.update(weight_hash="one", last_sync_step=5)
    with pytest.raises(ValueError, match="backwards"):
        manager.update(weight_hash="two", last_sync_step=4)


def test_weight_hash_changes_with_file_content(tmp_path: Path) -> None:
    weight = tmp_path / "model.safetensors"
    weight.write_bytes(b"weights-v0")
    first = hash_weight_files([weight])
    weight.write_bytes(b"weights-v1")
    second = hash_weight_files([weight])
    assert len(first) == 64
    assert first != second


def test_preview_is_not_visible_or_durable_until_commit(tmp_path: Path) -> None:
    path = tmp_path / "policy.json"
    manager = PolicyVersionManager(path, initial_weight_hash="v0")
    before_text = path.read_text(encoding="utf-8")
    candidate = manager.preview(weight_hash="v1", last_sync_step=1)

    assert candidate.policy_version == 1
    assert manager.state.policy_version == 0
    assert path.read_text(encoding="utf-8") == before_text

    committed = manager.commit(candidate)
    assert committed.policy_version == 1
    assert json.loads(path.read_text(encoding="utf-8"))["weight_hash"] == "v1"
