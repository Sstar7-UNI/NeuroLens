from __future__ import annotations

import math
from typing import Dict, List, Literal, Tuple

import tensorflow as tf
from tensorflow.keras import layers

from ..data_management.ImageRecord import ImageRecord
from .ImageOperator import ImageOperator

SplitName = Literal["train", "val", "test"]


class ImagePreprocessor:
    def __init__(
        self,
        width: int = 224,
        height: int = 224,
        pipeline: List[ImageOperator] | None = None,
        pipeline_key: str = "baseline",
        cache: Dict[Tuple[str, str, str], tf.Tensor] | None = None,
    ) -> None:
        self._height = height
        self._width = width
        self._pipeline: List[ImageOperator] = list(pipeline) if pipeline is not None else []
        self._pipeline_key = pipeline_key
        self._cache: Dict[Tuple[str, str, str], tf.Tensor] = cache if cache is not None else {}
        self._norm_fitted_split: SplitName | None = None
        self._normalization = layers.Normalization(axis=-1)
        self._rotation = layers.RandomRotation(0.05, fill_mode="constant")
        self._translation = layers.RandomTranslation(
            0.05, 0.05, fill_mode="constant"
        )
        self._zoom = layers.RandomZoom(
            (-0.1, 0.1), fill_mode="constant"
        )

    @property
    def normalization(self):
        return self._normalization

    @property
    def pipeline(self) -> List[ImageOperator]:
        return self._pipeline

    def setPipeline(
        self,
        pipeline: List[ImageOperator],
        pipeline_key: str | None = None,
    ) -> None:
        self._pipeline = list(pipeline)
        if pipeline_key is not None:
            self._pipeline_key = pipeline_key
        self._cache.clear()

    def setNormalization(self, mean: float, std: float) -> None:
        mean = float(mean)
        std = float(std)

        if not math.isfinite(mean) or not math.isfinite(std) or std < 0:
            raise ValueError("Normalization parameters must be finite and std non-negative")

        variance = max(std * std, tf.keras.backend.epsilon())

        self._normalization = layers.Normalization(
            axis=-1,
            mean=[mean],
            variance=[variance],
        )
        self._norm_fitted_split = "train"

    def decode(self, path: str) -> tf.Tensor:
        contents = tf.io.read_file(path)
        image = tf.io.decode_image(
            contents,
            channels=1,
            expand_animations=False,
        )
        image = tf.image.convert_image_dtype(image, tf.float32)

        return tf.image.resize_with_pad(
            image,
            self._height,
            self._width,
        )

    def preprocess(self, path: str) -> tf.Tensor:
        image = self.preprocessBeforeNormalization(path)
        image = self.normalize(image)
        return image

    def fitNormalization(
        self,
        samples: List[ImageRecord],
        split: SplitName = "train",
    ) -> None:
        if split != "train":
            raise ValueError(f"Normalization may only be fitted on 'train', got '{split}'.")
        if not samples:
            return
        paths = [record.imagePath for record in samples]
        dataset = tf.data.Dataset.from_tensor_slices(paths)
        dataset = (
            dataset.map(
                self.preprocessBeforeNormalization,
                num_parallel_calls=tf.data.AUTOTUNE,
            )
            .batch(32)
            .prefetch(tf.data.AUTOTUNE)
        )
        self._normalization.adapt(dataset)
        self._norm_fitted_split = "train"

    def augment(self, image: tf.Tensor, copies: int) -> List[tf.Tensor]:
        if copies <= 0:
            return []
        batch = tf.repeat(tf.expand_dims(image, 0), repeats=copies, axis=0)
        batch = self.augmentBatch(batch)
        return list(tf.unstack(batch, num=copies, axis=0))

    def buildDataset(
        self,
        samples: List[ImageRecord],
        split: SplitName = "train",
        shuffle: bool = False,
        shuffle_buffer: int = 4480,
        batch_size: int | None = None,
    ) -> tf.data.Dataset:
        if split == "train" and self._norm_fitted_split != "train":
            raise RuntimeError(
                "Call fitNormalization(train_samples, split='train') before building train dataset."
            )
        paths = [record.imagePath for record in samples]
        labels = [int(record.label) for record in samples]

        dataset = tf.data.Dataset.from_tensor_slices((paths, labels))
        if shuffle and len(samples) > 1:
            dataset = dataset.shuffle(
                buffer_size=min(shuffle_buffer, len(samples)),
                reshuffle_each_iteration=True,
            )

        dataset = dataset.map(
            lambda path, label: (
                self.preprocess(path),
                tf.one_hot(label, 4),
            ),
            num_parallel_calls=tf.data.AUTOTUNE,
        )
        if batch_size is not None:
            dataset = dataset.batch(batch_size)
        return dataset.prefetch(tf.data.AUTOTUNE)

    def _applyOperators(self, image: tf.Tensor) -> tf.Tensor:
        for operator in self._pipeline:
            image = operator.apply(image)
        return image

    def preprocessBeforeNormalization(self, path: str) -> tf.Tensor:
        key_str = (
            path.numpy().decode("utf-8")
            if isinstance(path, tf.Tensor) and hasattr(path, "numpy")
            else None
        )
        cache_key = (
            (self._pipeline_key, key_str, "pre_norm")
            if key_str is not None
            else None
        )
        if cache_key is not None and cache_key in self._cache:
            return self._cache[cache_key]
        image = self.decode(path)
        image = self._applyOperators(image)
        if cache_key is not None:
            self._cache[cache_key] = image
        return image

    def normalize(self, image: tf.Tensor) -> tf.Tensor:
        expanded = tf.expand_dims(image, 0) if image.shape.rank == 3 else image
        normalized = self._normalization(expanded)
        return tf.squeeze(normalized, axis=0) if image.shape.rank == 3 else normalized

    def applyOperators(self, image: tf.Tensor) -> tf.Tensor:
        return self._applyOperators(image)

    def augmentBatch(self, images: tf.Tensor) -> tf.Tensor:
        images = self._rotation(images, training=True)
        images = self._translation(images, training=True)
        images = self._zoom(images, training=True)
        return images