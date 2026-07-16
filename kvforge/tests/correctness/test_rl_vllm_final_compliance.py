from __future__ import annotations

import json
import re
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
SPEC = ROOT.parent / "RL_VLLM.md"
COMPLIANCE = ROOT / "RL_VLLM_COMPLIANCE.md"


G_ARTIFACTS = {
    "G01": "artifacts/g01_auto_placement_matrix.json",
    "G02": "artifacts/g02_kv_autotuner_summary.json",
    "G03": "artifacts/g03_model_capability_probe.json",
    "G04": "artifacts/g04_ddp_training.json",
    "G05": "artifacts/g05_qlora_training.json",
    "G06": "artifacts/g06_torch_compile_training.json",
    "G07": "artifacts/g07_vllm_optimization_matrix.json",
    "G08": "artifacts/g08_speculative_decoding_matrix.json",
    "G09": "artifacts/g09_fsdp2_tp2_colocate.json",
    "G10": "artifacts/g10_sync_async_matrix.json",
    "G11": "artifacts/g11_lmcache_cpu_offload_matrix.json",
    "G12": "artifacts/g12_triton_grpo_loss_matrix.json",
    "G13": "artifacts/g13_lora_sync_matrix.json",
    "G14": "artifacts/g14_w1_matrix.json",
    "G15": "artifacts/g15_w3_matrix.json",
    "G16": "artifacts/g16_w4_matrix.json",
    "G17": "artifacts/g17_fp8_quality_gate.json",
    "G18": "artifacts/g18_system_observability.json",
    "G19": "artifacts/g19_experiment_methodology.json",
    "G20": "artifacts/g20_model_scale_strategy.json",
    "G21": "artifacts/g21_trl_grpo_reference.json",
    "G22": "artifacts/g22_policy_cache_fault_injection.json",
}


MILESTONE_REPORTS = [
    "reports/m0_hardware_environment_report.md",
    "reports/m1_unified_serving_report.md",
    "reports/m2_kv_control_plane_report.md",
    "reports/m3_training_framework_report.md",
    "reports/m4_grpo_weight_sync_report.md",
    "reports/inference_report.md",
    "reports/rl_system_report.md",
    "reports/ablation_report.md",
]


def test_canonical_spec_retains_all_required_sections() -> None:
    text = SPEC.read_text(encoding="utf-8")
    for heading in (
        "# 一、项目最核心的技术故事",
        "# 二、总体架构",
        "# 三、模块设计",
        "# 四、重点优化项",
        "# 五、消融实验矩阵",
        "# 六、压测工作负载设计",
        "# 七、模型规模策略",
        "# 八、演示任务选择",
        "# 九、实施里程碑",
        "# 十、推荐代码目录",
        "# 十一、简历呈现方式",
    ):
        assert heading in text
    for workload in ("W1：短对话", "W2：长 Prefill", "W3：共享", "W4：GRPO", "W5：混合"):
        assert workload in text
    for milestone in range(6):
        assert f"M{milestone}：" in text


def test_g01_to_g22_rows_are_all_completed_and_artifact_backed() -> None:
    text = COMPLIANCE.read_text(encoding="utf-8")
    rows = {}
    for line in text.splitlines():
        match = re.match(r"\| (G\d{2}) \|.*?\| ([^|]+) \|", line)
        if match:
            rows[match.group(1)] = {"status": match.group(2).strip(), "line": line}
    assert list(rows) == list(G_ARTIFACTS)
    for identifier, artifact in G_ARTIFACTS.items():
        assert rows[identifier]["status"] == "已完成"
        assert artifact in rows[identifier]["line"]
        path = ROOT / artifact
        assert path.is_file() and path.stat().st_size > 0
        payload = json.loads(path.read_text(encoding="utf-8"))
        assert isinstance(payload, dict) and payload


def test_milestone_reports_and_final_surfaces_exist() -> None:
    for relative in MILESTONE_REPORTS:
        path = ROOT / relative
        assert path.is_file() and path.stat().st_size > 0
    for relative in (
        "benchmarks/raw_requests.jsonl",
        "benchmarks/results.parquet",
        "dashboards/grafana/kvforge-overview.json",
        "PROJECT_STATUS.md",
        "README.md",
    ):
        path = ROOT / relative
        assert path.is_file() and path.stat().st_size > 0


def test_tutorial_index_covers_zero_through_twenty_five() -> None:
    index = (ROOT / "tutorials/README.md").read_text(encoding="utf-8")
    rows = {}
    for match in re.finditer(r"\| (\d+) \| \[([^]]+\.md)\]\(([^)]+)\)", index):
        rows[int(match.group(1))] = (match.group(2), match.group(3))
    assert sorted(rows) == list(range(26))
    for number, (label, target) in rows.items():
        assert label.startswith(f"{number:02d}_")
        path = ROOT / "tutorials" / target
        assert path.is_file() and path.stat().st_size > 0
    assert "25_policy_cache_fault_injection_from_zero.md" in index


def test_status_surfaces_claim_completion_without_hiding_boundaries() -> None:
    compliance = COMPLIANCE.read_text(encoding="utf-8")
    project = (ROOT / "PROJECT_STATUS.md").read_text(encoding="utf-8")
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert "主线与全文实施均已完成" in compliance
    assert "总项目状态：**已完成**" in project
    assert "全文状态：已完成" in readme
    assert "NFS、断电或真实 vLLM abort 性能" in project
    assert "量化数值仅为容量下界" in project
