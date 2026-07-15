from __future__ import annotations

from pathlib import Path

from kvforge.train.config import load_train_config


def test_m3_configs_resolve_local_paths() -> None:
    root = Path(__file__).resolve().parents[2]
    single = load_train_config(root / "configs/train/qwen_sft_single.yaml")
    fsdp = load_train_config(root / "configs/train/qwen_sft_fsdp2.yaml")
    assert single.mode == "single"
    assert fsdp.mode == "fsdp2"
    assert fsdp.activation_checkpointing
    assert single.dataset_path.is_file()
    assert fsdp.lora_targets == ("q_proj", "v_proj")
