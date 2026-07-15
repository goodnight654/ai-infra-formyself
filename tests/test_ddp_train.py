import unittest

from training.ddp_train import global_batch_size, scaling_efficiency


class DdpTrainTests(unittest.TestCase):
    def test_global_batch_size(self):
        self.assertEqual(global_batch_size(4, 2, 3), 24)

    def test_scaling_efficiency(self):
        self.assertAlmostEqual(scaling_efficiency(100.0, 180.0, 2), 0.9)
        self.assertEqual(scaling_efficiency(0.0, 180.0, 2), 0.0)


if __name__ == "__main__":
    unittest.main()
