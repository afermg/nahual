"""Official Cell Painting CNN v1 inference on aligned nuclei or cell crops."""

import hashlib
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import tensorflow as tf
from deepprofiler.imaging.boxes import X_KEY, Y_KEY, prepare_boxes
from deepprofiler.imaging.cropping import crop_graph
from deepprofiler.profiling import build_model

from locations import nuclei_centroids as nuclei_centroids

CHANNELS = ("DNA", "RNA", "ER", "AGP", "Mito")
CHECKPOINT_SHA256 = "87b756f579336d606fd3d387b04bd2d422f9d410e5635a5d6b2cda7615833e73"
UPSTREAM_REVISION = "eb3ac970c5f527c7ffff2b3db9964e7361ba46b0"
BOX_SIZE = 128
FEATURE_DIM = 1280


def config(height, width):
    return {
        "dataset": {
            "images": {"height": height, "width": width, "channels": list(CHANNELS)},
            "locations": {
                "mode": "single_cells",
                "box_size": BOX_SIZE,
                "mask_objects": False,
            },
        },
        "train": {"model": {"params": {"conv_blocks": 0}}},
        "profile": {"feature_layer": "pool5"},
        "num_classes": 490,
    }


class Encoder:
    def __init__(self, weights: Path, *, device="cpu", batch_size=16, threads=3):
        if device not in {"cpu", "cuda"}:
            raise ValueError("device must be cpu or cuda (one visible GPU)")
        if type(batch_size) is not int or not 1 <= batch_size <= 64:
            raise ValueError("batch_size must be an integer in [1, 64]")
        if type(threads) is not int or not 1 <= threads <= 16:
            raise ValueError("threads must be an integer in [1, 16]")
        with Path(weights).open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != CHECKPOINT_SHA256:
                raise ValueError(
                    "Checkpoint is not the official Zenodo 7114558 release"
                )

        tf.config.experimental.enable_tensor_float_32_execution(False)
        self.batch_size = batch_size
        self.graph = tf.Graph()
        options = tf.compat.v1.ConfigProto(
            intra_op_parallelism_threads=threads,
            inter_op_parallelism_threads=1,
            allow_soft_placement=False,
        )
        if device == "cpu":
            options.device_count["GPU"] = 0
        options.gpu_options.allow_growth = True
        if device == "cuda":
            options.gpu_options.per_process_gpu_memory_fraction = 0.15
        self.session = tf.compat.v1.Session(graph=self.graph, config=options)
        try:
            if (
                device == "cuda"
                and sum(
                    item.device_type == "GPU" for item in self.session.list_devices()
                )
                != 1
            ):
                raise RuntimeError("CUDA requires exactly one working visible TF GPU")
            self._load(str(weights), device)
        except BaseException:
            self.close()
            raise

    def _load(self, weights, device):
        with self.graph.as_default(), self.session.as_default():
            with tf.device("/CPU:0"):
                self.images = tf.compat.v1.placeholder(
                    tf.float32, (None, None, None, len(CHANNELS))
                )
                self.boxes = tf.compat.v1.placeholder(tf.float32, (None, 4))
                self.indices = tf.compat.v1.placeholder(tf.int32, (None,))
                self.crops = crop_graph(
                    self.images, self.boxes, self.indices, None, BOX_SIZE
                )
            with tf.device("/CPU:0" if device == "cpu" else "/GPU:0"):
                model = build_model(config(BOX_SIZE, BOX_SIZE))
                model.layers[-1]._name = "classifier"
                backbone = tf.keras.Model(model.inputs, model.get_layer("pool5").output)
                self.features = backbone(self.crops, training=False)
            with h5py.File(weights, "r") as checkpoint:
                for layer in backbone.layers:
                    if layer.weights:
                        group = checkpoint[layer.name]
                        shapes = [
                            group[name].shape for name in group.attrs["weight_names"]
                        ]
                        if shapes != [tuple(weight.shape) for weight in layer.weights]:
                            raise ValueError(
                                f"Checkpoint weight mismatch at {layer.name}"
                            )
            model.load_weights(weights, by_name=True)

    def close(self):
        self.session.close()

    def _run(self, images, boxes, indices, *, crops_only=False):
        return self.session.run(
            self.crops if crops_only else self.features,
            {
                self.images: images,
                self.boxes: boxes,
                self.indices: indices,
            },
        )

    @staticmethod
    def _boxes(image, centers):
        if (
            image.ndim != 3
            or image.shape[-1] != len(CHANNELS)
            or min(image.shape[:2]) < 2
        ):
            raise ValueError("Expected one HWC field with five channels")
        if (
            centers.ndim != 2
            or centers.shape[1] != 2
            or not np.isfinite(centers).all()
            or (centers < 0).any()
            or (centers >= image.shape[1::-1]).any()
        ):
            raise ValueError("Expected in-bounds zero-based (x, y) centers")
        locations = pd.DataFrame({X_KEY: centers[:, 0], Y_KEY: centers[:, 1]})
        boxes, indices, _, _ = prepare_boxes(
            {"locations": [locations], "targets": [[]], "images": [image]},
            config(*image.shape[:2]),
        )
        return boxes, indices

    @staticmethod
    def _validate_pixels(pixels):
        if pixels.dtype not in (np.uint8, np.uint16, np.float32):
            raise ValueError("Expected uint8, uint16 or float32 intensities")
        if pixels.dtype == np.float32 and (
            not np.isfinite(pixels).all() or (pixels < 0).any()
        ):
            raise ValueError("Intensity floats must be finite and nonnegative")

    def profile_site(self, image, centers, *, crops_only=False):
        self._validate_pixels(image)
        boxes, indices = self._boxes(image, np.asarray(centers))
        shape = (BOX_SIZE, BOX_SIZE, len(CHANNELS)) if crops_only else (FEATURE_DIM,)
        output = np.empty((len(boxes), *shape), dtype=np.float32)
        field = np.ascontiguousarray(image, dtype=np.float32)[None]
        for start in range(0, len(boxes), self.batch_size):
            batch = slice(start, start + self.batch_size)
            output[batch] = self._run(
                field, boxes[batch], indices[batch], crops_only=crops_only
            )
        if not np.isfinite(output).all():
            raise ValueError("Non-finite model output")
        return output

    def profile_crops(self, pixels):
        self._validate_pixels(pixels)
        if pixels.ndim != 4 or pixels.shape[1:] != (len(CHANNELS), BOX_SIZE, BOX_SIZE):
            raise ValueError("Expected NCYX cell crops shaped (N, 5, 128, 128)")
        output = np.empty((len(pixels), FEATURE_DIM), dtype=np.float32)
        for start in range(0, len(pixels), self.batch_size):
            batch = pixels[start : start + self.batch_size].transpose(0, 2, 3, 1)
            boxes = np.broadcast_to(np.float32([0, 0, 1, 1]), (len(batch), 4))
            output[start : start + len(batch)] = self._run(
                batch, boxes, np.arange(len(batch), dtype=np.int32)
            )
        if not np.isfinite(output).all():
            raise ValueError("Non-finite model output")
        return output
