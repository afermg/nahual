"""Compare the wrapper and Nahual IPC with upstream Profile on real cells."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

import numpy as np
import pandas as pd
import tensorflow as tf
from deepprofiler.dataset.image_dataset import ImageDataset
from deepprofiler.dataset.metadata import Metadata
from deepprofiler.dataset.target import MetadataColumnTarget
from deepprofiler.imaging.boxes import X_KEY, Y_KEY
from deepprofiler.profiling import Profile
from nahual.process import dispatch_setup_process
from PIL import Image

from encoder import CHANNELS, Encoder, config, nuclei_centroids


def reference(root, image, centers, weights):
    settings = config(*image.shape[:2])
    locations = root / "locations" / "BR00116991"
    locations.mkdir(parents=True)
    pd.DataFrame(centers, columns=[X_KEY, Y_KEY]).to_csv(
        locations / "A01-1-Nuclei.csv", index=False
    )
    index = root / "index.csv"
    pd.DataFrame(
        [
            dict(
                Metadata_Plate="BR00116991",
                Metadata_Well="A01",
                Metadata_Site=1,
                Class="DMSO",
                **dict(zip(CHANNELS, CHANNELS)),
            )
        ]
    ).to_csv(index, index=False)
    settings["train"]["validation"] = {"batch_size": 16}
    settings["profile"].update(checkpoint=weights.name, batch_size=16)
    settings["paths"] = dict(
        locations=str(locations.parent),
        checkpoints=str(weights.parent),
        features=str(root / "reference"),
    )
    meta = Metadata(str(index))
    dataset = ImageDataset(
        meta, "Class", CHANNELS, str(root), lambda _: "BR00116991/A01-1", settings
    )
    dataset.add_target(MetadataColumnTarget("Class", ["DMSO"]))
    options = tf.compat.v1.ConfigProto(
        device_count={"GPU": 0},
        intra_op_parallelism_threads=3,
        inter_op_parallelism_threads=1,
    )
    with tf.Graph().as_default(), tf.compat.v1.Session(config=options).as_default():
        profiler = Profile(settings, dataset)
        profiler.configure()
        profiler.extract_features(None, image, meta.data.iloc[0])
        crops = profiler.profile_crop_generator.image_pool
    with np.load(root / "reference/BR00116991/A01/1.npz") as data:
        return data["features"], crops


def ipc(root, crops, expected, weights):
    socket = root / "server.ipc"
    address = f"ipc://{socket}"
    server = Path(__file__).with_name("server.py")
    with subprocess.Popen(
        [sys.executable, "-B", str(server), address, "--weights", str(weights)],
        env=dict(os.environ, CUDA_VISIBLE_DEVICES="-1"),
    ) as process:
        try:
            for _ in range(300):
                if socket.exists():
                    break
                if process.poll() is not None:
                    raise RuntimeError("IPC server exited before setup")
                time.sleep(0.1)
            else:
                raise TimeoutError("IPC socket did not appear")
            setup, profile = dispatch_setup_process("deepprofiler-cpcnn-v1")
            data = setup({"channels": CHANNELS}, address=address, timeout_ms=60000)
            assert data["layer"] == "pool5" and data["embedding_dim"] == 1280
            result = profile(
                crops[:5].transpose(0, 3, 1, 2), address=address, timeout_ms=60000
            )
            np.testing.assert_allclose(result, expected[:5], rtol=2e-4, atol=3e-5)
        finally:
            process.terminate()
            process.wait(timeout=10)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("upstream", type=Path)
    parser.add_argument("weights", type=Path)
    args = parser.parse_args()
    site = args.upstream / "tests/data/cpg0000/BR00116991/A01-1"

    def channel_pixels(channel):
        with Image.open(next(site.glob(f"*-ch{channel}sk*.tiff"))) as plane:
            return np.asarray(plane)

    image = np.stack([channel_pixels(channel) for channel in (5, 3, 4, 1, 2)], axis=-1)
    centers = pd.read_csv(site / "Nuclei.csv")[
        ["AreaShape_Center_X", "AreaShape_Center_Y"]
    ].to_numpy()
    assert image.shape == (1080, 1080, 5) and len(centers) == 109
    labels = np.zeros((6, 8), dtype=np.uint16)
    labels[1, 3:5] = 9
    labels[4:6, 2] = 4
    ids, objects = nuclei_centroids(labels)
    np.testing.assert_array_equal(ids, [4, 9])
    np.testing.assert_array_equal(objects, [[2, 4.5], [3.5, 1]])
    with tempfile.TemporaryDirectory(prefix="cpcnn-") as tmp:
        root = Path(tmp)
        expected, crops = reference(root, image, centers, args.weights.resolve())
        encoder = Encoder(args.weights)
        try:
            actual = encoder.profile_site(image, centers)
            np.testing.assert_array_equal(
                encoder.profile_site(image, centers, crops_only=True), crops
            )
            np.testing.assert_allclose(actual, expected, rtol=2e-4, atol=3e-5)
            assert (
                actual.shape == (109, 1280)
                and actual.dtype == np.float32
                and actual.std() > 0
            )
            assert encoder.profile_site(image, np.empty((0, 2))).shape == (0, 1280)
            ipc(root, crops, expected, args.weights.resolve())
        finally:
            encoder.close()
        print(
            json.dumps(
                dict(
                    site="cpg0000/BR00116991/A01/1",
                    cells=len(actual),
                    features=actual.shape[1],
                    crop_max_abs=0.0,
                    feature_max_abs=float(np.max(np.abs(actual - expected))),
                    ipc="pass",
                )
            )
        )


if __name__ == "__main__":
    main()
