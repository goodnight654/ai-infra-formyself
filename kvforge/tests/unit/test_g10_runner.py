from __future__ import annotations

from pathlib import Path

from kvforge.rl.config import RLConfig, load_rl_config
from scripts.run_g10_async_rollout_matrix import _materialize_config


def test_materialized_g10_artifact_paths_are_not_double_resolved(
    tmp_path: Path, monkeypatch
) -> None:
    model = tmp_path / "model"
    model.mkdir()
    dataset = tmp_path / "data.jsonl"
    dataset.write_text("{}\n", encoding="utf-8")
    base = RLConfig(
        name="base",
        model_path=model,
        tokenizer_path=model,
        dataset_path=dataset,
        output_dir=tmp_path / "unused-output",
        result_dir=tmp_path / "unused-result",
        replay_path=tmp_path / "unused-replay.jsonl",
        policy_state_path=tmp_path / "unused-policy.json",
    )
    monkeypatch.chdir(tmp_path)
    relative_run_dir = Path("benchmarks/raw/g10/sync/repeat-01").absolute()
    relative_run_dir.mkdir(parents=True)

    path = _materialize_config(
        base,
        run_dir=relative_run_dir,
        repeat=1,
        nccl_master_port=29999,
    )
    resolved = load_rl_config(path)

    assert resolved.result_dir == relative_run_dir / "results"
    assert resolved.replay_path == relative_run_dir / "rollouts.jsonl"
    assert "benchmarks/raw/g10/sync/repeat-01/benchmarks/raw" not in str(resolved.result_dir)
