import unittest

from scripts.nccl_baseline import estimate_all_reduce_bus_bandwidth_gbps


class NcclBaselineTests(unittest.TestCase):
    def test_estimate_all_reduce_bus_bandwidth_for_two_gpus(self):
        gbps = estimate_all_reduce_bus_bandwidth_gbps(
            numel=1024 * 1024,
            element_size=4,
            world_size=2,
            avg_ms=1.0,
        )

        self.assertAlmostEqual(gbps, 8.388608, places=6)

    def test_estimate_all_reduce_bus_bandwidth_handles_zero_time(self):
        self.assertEqual(
            estimate_all_reduce_bus_bandwidth_gbps(
                numel=1024,
                element_size=4,
                world_size=2,
                avg_ms=0.0,
            ),
            0.0,
        )


if __name__ == "__main__":
    unittest.main()
