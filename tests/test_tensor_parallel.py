import unittest

import torch

from training.toy_tensor_parallel import partition_range


class TensorParallelTests(unittest.TestCase):
    def test_partition_range_covers_dimension(self):
        self.assertEqual(partition_range(8, 0, 2), (0, 4))
        self.assertEqual(partition_range(8, 1, 2), (4, 8))

    def test_partition_requires_divisibility(self):
        with self.assertRaises(ValueError):
            partition_range(7, 0, 2)


if __name__ == "__main__":
    unittest.main()
