import unittest

from scripts.collect_env import parse_nvidia_smi_gpu_csv, render_env_report, render_gpu_inventory


class CollectEnvTests(unittest.TestCase):
    def test_parse_nvidia_smi_gpu_csv_extracts_gpu_rows(self):
        raw = (
            "0, NVIDIA RTX PRO 6000 Blackwell Workstation Edition, 97887, 580.105.08\n"
            "1, NVIDIA RTX PRO 6000 Blackwell Workstation Edition, 97887, 580.105.08\n"
        )

        rows = parse_nvidia_smi_gpu_csv(raw)

        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[0]["index"], "0")
        self.assertEqual(rows[0]["name"], "NVIDIA RTX PRO 6000 Blackwell Workstation Edition")
        self.assertEqual(rows[0]["memory_total_mib"], "97887")
        self.assertEqual(rows[0]["driver_version"], "580.105.08")

    def test_render_gpu_inventory_marks_empty_inventory(self):
        rendered = render_gpu_inventory([])

        self.assertIn("未检测到 GPU", rendered)

    def test_render_env_report_shows_command_paths_and_nccl_source(self):
        env = {
            "collected_at": "2026-07-09T10:00:00",
            "hostname": "pisces4",
            "system": {
                "os": "Rocky Linux 9.7",
                "kernel": "5.14",
                "python": "3.13.13",
                "conda_default_env": "base",
            },
            "driver_cuda_version": "13.0",
            "nvcc_cuda_version": "13.0",
            "command_paths": {
                "nvidia-smi": "/usr/bin/nvidia-smi",
                "nvcc": "/usr/local/cuda/bin/nvcc",
                "nccl": "not found",
            },
            "commands": {
                "nvidia_smi_query": {"status": "ok", "returncode": 0},
                "nvidia_smi": {"status": "ok", "returncode": 0},
                "nvcc": {"status": "ok", "returncode": 0},
            },
            "torch": {
                "version": "2.11.0+cu130",
                "cuda_available": True,
                "torch_cuda_version": "13.0",
                "nccl_version": "2.28.9",
                "devices": [],
            },
            "vllm_version": "not installed",
        }

        rendered = render_env_report(env)

        self.assertIn("nvcc path", rendered)
        self.assertIn("/usr/local/cuda/bin/nvcc", rendered)
        self.assertIn("NCCL source", rendered)
        self.assertIn("PyTorch bundled/runtime", rendered)
        self.assertIn("nccl command", rendered)
        self.assertIn("not found", rendered)


if __name__ == "__main__":
    unittest.main()
