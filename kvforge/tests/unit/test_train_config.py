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

    g09 = load_train_config(root / "configs/train/qwen_g09_fsdp2_colocate.yaml")
    assert g09.mode == "fsdp2"
    assert g09.max_steps == 2
    assert g09.output_dir.name == "g09"


def test_training_extension_configs() -> None:
    root = Path(__file__).resolve().parents[2]
    ddp = load_train_config(root / "configs/train/qwen_sft_ddp.yaml")
    qlora = load_train_config(root / "configs/train/qwen_sft_qlora.yaml")
    eager = load_train_config(root / "configs/train/qwen_sft_g06_eager.yaml")
    compiled = load_train_config(root / "configs/train/qwen_sft_g06_compile.yaml")
    assert ddp.mode == "ddp"
    assert ddp.replicate_data_for_correctness
    assert qlora.qlora_enabled and qlora.qlora_quant_type == "nf4"
    assert not eager.torch_compile_enabled
    assert not eager.bf16
    assert eager.attention_implementation == "eager"
    assert compiled.torch_compile_enabled
    assert not compiled.bf16
    assert compiled.torch_compile_backend == "inductor"
    assert compiled.torch_compile_dynamic
    assert compiled.attention_implementation == "eager"
