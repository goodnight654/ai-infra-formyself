from pathlib import Path

from scripts.run_g12_triton_loss_matrix import _source_record


def test_g12_relative_config_provenance_resolves_from_repository_root(
    tmp_path: Path, monkeypatch
) -> None:
    monkeypatch.chdir(tmp_path)
    record = _source_record(Path("configs/rl/g12_triton_loss.yaml"))
    assert record["path"] == "configs/rl/g12_triton_loss.yaml"
    assert len(record["sha256"]) == 64
