import argparse
import tempfile
import unittest
from pathlib import Path

import torch

from training import mini_gpt_train


def make_args(tmp: Path, max_steps: int, *, resume: str = "") -> argparse.Namespace:
    return mini_gpt_train.build_parser().parse_args(
        [
            "--device", "cpu",
            "--precision", "fp32",
            "--model-size", "tiny",
            "--vocab-size", "64",
            "--seq-len", "8",
            "--batch-size", "2",
            "--max-steps", str(max_steps),
            "--warmup-steps", "0",
            "--log-interval", "0",
            "--checkpoint", str(tmp / "checkpoint.pt"),
            "--metrics-json", str(tmp / f"metrics-{max_steps}.json"),
            *( ["--resume", resume] if resume else [] ),
        ]
    )


class MiniGPTTests(unittest.TestCase):
    def test_forward_shape_and_loss(self):
        config = mini_gpt_train.ModelConfig(
            vocab_size=32, seq_len=8, n_layer=1, n_head=2, n_embd=16
        )
        model = mini_gpt_train.MiniGPT(config)
        inputs = torch.randint(0, 32, (2, 8))
        logits, loss = model(inputs, inputs)
        self.assertEqual(tuple(logits.shape), (2, 8, 32))
        self.assertIsNotNone(loss)
        self.assertTrue(torch.isfinite(loss))

    def test_checkpoint_resume_preserves_step(self):
        with tempfile.TemporaryDirectory() as directory:
            tmp = Path(directory)
            first = mini_gpt_train.run_training(make_args(tmp, 2))
            resumed = mini_gpt_train.run_training(
                make_args(tmp, 3, resume=str(tmp / "checkpoint.pt"))
            )
            self.assertEqual(first["max_steps"], 2)
            self.assertEqual(resumed["resumed_from_step"], 2)
            checkpoint = torch.load(tmp / "checkpoint.pt", weights_only=False)
            self.assertEqual(checkpoint["completed_steps"], 3)


if __name__ == "__main__":
    unittest.main()
