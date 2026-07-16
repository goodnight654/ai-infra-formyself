from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[2]
ARTIFACT = ROOT / "artifacts/g22_policy_cache_fault_injection.json"
IMPLEMENTATION_COMMIT = "1a507bee4358cedd9981d2348d7ee206a9443f73"


def _load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


@pytest.fixture(scope="module")
def result() -> dict:
    assert ARTIFACT.is_file()
    return _load(ARTIFACT)


def test_g22_result_is_clean_implementation_commit_bound(result: dict) -> None:
    assert result["schema_version"] == 1
    assert result["pass"] is True
    assert result["implementation_commit"] == IMPLEMENTATION_COMMIT
    assert result["provenance"]["git"] == {
        "commit": IMPLEMENTATION_COMMIT,
        "branch": "codex/kvforge-rl-vllm",
        "dirty": False,
        "status_porcelain": [],
    }
    assert result["validation_failures"] == []


def test_formal_stress_dimensions_and_aggregate_are_exact(result: dict) -> None:
    methodology = result["methodology"]
    assert methodology["repeats"] == 3
    assert methodology["process_start_method"] == "spawn"
    assert methodology["reader_processes_per_repeat"] == 4
    assert methodology["normal_commits_per_repeat"] == 64
    assert methodology["contending_writers_per_repeat"] == 8
    assert methodology["inflight_requests_per_repeat"] == 32
    assert methodology["crash_phases"] == [
        "after_temp_fsync",
        "after_replace",
        "after_directory_fsync",
    ]
    assert methodology["hard_crash_primitive"] == "os._exit(91)"
    assert methodology["gpu_required"] is False
    aggregate = result["aggregate"]
    assert aggregate["passing_repeats"] == 3
    assert aggregate["total_reader_observations"] == 1565
    assert aggregate["total_normal_commits"] == 192
    assert aggregate["total_contention_conflicts"] == 21
    assert aggregate["total_hard_crashes"] == 9
    assert aggregate["total_hash_mismatches_rejected"] == 3
    assert aggregate["total_inflight_requests_aborted"] == 96


def test_every_raw_file_is_present_and_hash_bound(result: dict) -> None:
    assert len(result["repeats"]) == 3
    for repeat in result["repeats"]:
        assert repeat["pass"] is True
        assert repeat["validation_failures"] == []
        assert len(repeat["raw_files"]) == 26
        for raw in repeat["raw_files"]:
            path = ROOT / raw["path"]
            assert path.is_file()
            assert path.stat().st_size == raw["bytes"]
            assert _sha256(path) == raw["sha256"]


def test_reader_histories_are_linearizable_committed_snapshots(result: dict) -> None:
    for repeat in result["repeats"]:
        linear = repeat["reader_linearization"]
        assert linear["pass"] is True
        assert linear["reader_processes"] == 4
        assert linear["commits"] == 64
        assert linear["final_version"] == 64
        raw_dir = ROOT / repeat["raw_dir"] / "reader-linearization"
        committed = _load(raw_dir / "committed-states.json")
        by_version = {row["policy_version"]: row for row in committed}
        assert sorted(by_version) == list(range(65))
        for reader in linear["reader_summaries"]:
            rows = [
                json.loads(line)
                for line in (ROOT / reader["path"]).read_text(encoding="utf-8").splitlines()
                if line
            ]
            versions = [row["state"]["policy_version"] for row in rows]
            assert versions == sorted(versions)
            assert 0 <= versions[0] <= versions[-1]
            assert versions[-1] == 64
            assert all(row["state"] == by_version[row["state"]["policy_version"]] for row in rows)


def test_compare_and_swap_allows_one_writer_per_version(result: dict) -> None:
    for repeat in result["repeats"]:
        contention = repeat["writer_contention"]
        assert contention["pass"] is True
        assert contention["contenders"] == 8
        assert contention["committed"] == 1
        assert contention["conflicts"] == 7
        assert contention["exit_codes"] == [0] * 8
        assert contention["durable_state"] == contention["winner"]["state"]
        assert contention["durable_state"]["policy_version"] == 1


def test_all_hard_crash_phases_recover_to_an_atomic_state(result: dict) -> None:
    expected = {
        "after_temp_fsync": 0,
        "after_replace": 1,
        "after_directory_fsync": 1,
    }
    for repeat in result["repeats"]:
        crash = repeat["crash_recovery"]
        assert crash["pass"] is True
        assert crash["hard_exit_code"] == 91
        assert {case["phase"] for case in crash["cases"]} == set(expected)
        for case in crash["cases"]:
            assert case["pass"] is True
            assert case["exit_code"] == 91
            assert case["expected_recovered_version"] == expected[case["phase"]]
            assert case["recovered"]["policy_version"] == expected[case["phase"]]
            assert case["primary_before_recovery"] == case["recovered"]
            assert case["orphan_temps_after_recovery"] == []
            if case["phase"] == "after_temp_fsync":
                assert len(case["orphan_temps_before_recovery"]) == 1


def test_receiver_hash_mismatch_never_publishes_candidate(result: dict) -> None:
    for repeat in result["repeats"]:
        mismatch = repeat["hash_mismatch"]
        assert mismatch["pass"] is True
        assert mismatch["error"]["type"] == "WeightHashMismatchError"
        assert mismatch["candidate"]["policy_version"] == 1
        assert mismatch["before"] == mismatch["after"]
        assert mismatch["after"]["policy_version"] == 0
        assert mismatch["logical_version_unchanged"] is True
        assert mismatch["state_bytes_unchanged"] is True
        assert mismatch["state_file_sha256_before"] == mismatch["state_file_sha256_after"]


def test_inflight_abort_establishes_a_closed_commit_window(result: dict) -> None:
    for repeat in result["repeats"]:
        inflight = repeat["inflight_abort"]
        assert inflight["pass"] is True
        assert inflight["reject"]["error"]["type"] == "InFlightUpdateError"
        assert inflight["reject"]["active_request_preserved"] is True
        abort = inflight["abort"]
        assert abort["mode"] == "abort"
        assert abort["active_before"] == 32
        assert abort["active_after"] == 0
        assert abort["aborted"] == 32
        assert abort["cancelled_request_ids"] == list(range(32))
        assert abort["new_registration_blocked_during_commit_window"] is True
        assert all(row["policy_version"] == 0 for row in inflight["request_observations"])
        assert inflight["old_policy"]["policy_version"] == 0
        assert inflight["new_policy"]["policy_version"] == 1
        assert inflight["old_policy"]["cache_salt"] != inflight["new_policy"]["cache_salt"]
        assert inflight["registry_after_resume"] == {"accepting": True, "active": 0}
