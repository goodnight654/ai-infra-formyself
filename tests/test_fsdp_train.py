import tempfile
import unittest
from pathlib import Path

from training.fsdp_train import directory_size, zero_stage_components


class FsdpTrainTests(unittest.TestCase):
    def test_zero_stage_components(self):
        self.assertEqual(zero_stage_components(1), (True, False, False))
        self.assertEqual(zero_stage_components(2), (True, True, False))
        self.assertEqual(zero_stage_components(3), (True, True, True))
        with self.assertRaises(ValueError):
            zero_stage_components(0)

    def test_directory_size(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "a").write_bytes(b"123")
            (root / "sub").mkdir()
            (root / "sub/b").write_bytes(b"4567")
            self.assertEqual(directory_size(root), 7)


if __name__ == "__main__":
    unittest.main()
