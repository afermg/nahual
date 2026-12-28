"""Offline input and integrity checks; no model downloads required."""

from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from prepare import EXPORTS, checked
from server import JUMP, RXRX, process, selection, setup


class Contract(unittest.TestCase):
    @patch("server.load")
    def test_compatible_models(self, load):
        models = ["09_JUMP_SubCell_ECFP4_C", "01_JUMP_DINO_ECFP4_C"]

        def encoder(channel):
            def encode(batch):
                result = torch.zeros(len(batch), 128)
                result[:, channel] = batch[:, channel, 0, 0]
                return result

            return encode, 224

        load.side_effect = [encoder(0), encoder(1)]
        run, info = setup(root=Path(), device="cpu", model=models, channels=JUMP[::-1])
        pixels = np.zeros((2, 5, 1, 224, 224), dtype=np.uint8)
        pixels[:, -2:] = 127
        expected = np.zeros((2, 256), dtype=np.float32)
        expected[:, [0, 129]] = 1
        np.testing.assert_array_equal(run(pixels), expected)
        self.assertEqual([item["model"] for item in info["models"]], models)
        self.assertEqual(info["embedding_dim"], 256)

    def test_catalog(self):
        self.assertEqual(len(EXPORTS), 36)
        self.assertEqual(len({row["weights_sha256"] for row in EXPORTS.values()}), 36)
        for name in EXPORTS:
            channels = JUMP if "_JUMP_" in name else RXRX
            names, view, order = selection(name, channels[::-1])
            self.assertEqual(names, [name])
            self.assertEqual(view, name.split("_")[-1])
            self.assertEqual(order, list(reversed(range(len(channels)))))

    def test_incompatible_models(self):
        with self.assertRaises(ValueError):
            selection("13_Rxrx1_DINO_ESM2_C", JUMP)
        first, second = list(EXPORTS)[:2]
        for model in (
            [],
            "../other",
            [first, first],
            [first, second],
            [first, list(EXPORTS)[12]],
        ):
            with self.assertRaises(ValueError):
                selection(model, JUMP)
        for channels in (RXRX, JUMP[:-1], JUMP[:-1] + ("DNA",)):
            with self.assertRaises(ValueError):
                selection(first, channels)

    def test_bad_crops(self):
        shape = (1, 5, 224, 224)
        for invalid in (
            np.zeros((1, 5, 2, 224, 224)),
            np.zeros(shape, np.uint16),
            np.full(shape, np.nan),
            np.full(shape, 1.1),
            np.full(shape, -0.1),
        ):
            with self.assertRaises(ValueError):
                process(invalid, encoders=[], order=range(5), device="cpu")

    def test_reject_changed_file(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "checkpoint.pth"
            path.write_bytes(b"incomplete")
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                checked(path, "0" * 64)


if __name__ == "__main__":
    unittest.main()
