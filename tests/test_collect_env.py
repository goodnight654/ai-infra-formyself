import unittest

from scripts.collect_env import parse_nvidia_smi_gpu_csv, render_gpu_inventory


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


if __name__ == "__main__":
    unittest.main()
