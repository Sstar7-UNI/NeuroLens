from __future__ import annotations

import math
from typing import Dict, List, Literal, Tuple

import tensorflow as tf
from tensorflow.keras import layers

from ..data_management.ImageRecord import ImageRecord
from ..data_management.SplitType import SplitType
from .ImageOperator import ImageOperator
from ..data_management.TumorClass import TumorClass

SplitName = Literal["train", "val", "test"]
NormalizationSource = Literal["fitted", "loaded"]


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
        self._normalization_source: NormalizationSource | None = None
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
        return self._pipeline.copy()

    def setPipeline(
        self,
        pipeline: List[ImageOperator],
        pipeline_key: str | None = None,
    ) -> None:
        self._pipeline = list(pipeline)
        if pipeline_key is not None:
            self._pipeline_key = pipeline_key
        self._cache.clear()
        self._normalization = layers.Normalization(axis=-1)
        self._normalization_source = None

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
        self._normalization_source = "loaded"

    def decode(self, path: str) -> tf.Tensor:
        contents = tf.io.read_file(path)
        image = tf.io.decode_image(
            contents,
            channels=1,
            expand_animations=False,
        )
        image = tf.image.convert_image_dtype(image, tf.float32)
        image = tf.image.resize(image,[self._height, self._width],preserve_aspect_ratio=True,antialias=True)
        image = tf.image.resize_with_crop_or_pad(image,self._height,self._width)
        image = tf.ensure_shape(image,[self._height, self._width, 1])
        return image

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
            raise ValueError("Cannot fit normalization on an empty training set.")
        for record in samples:
            if record.split != SplitType.TRAINING:
                raise ValueError("Data leakage detected during normalization!")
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
        self._normalization_source = "fitted"

    def augment(self, image: tf.Tensor, copies: int, split: SplitName = "train") -> List[tf.Tensor]:

        if split != "train":
            raise ValueError(f"Augmentation is only allowed on training samples, got {split}.")
        if copies < 0:
            raise ValueError("Number of copies cannot be negative.")
        if copies == 0:
            return []
        batch = tf.repeat(tf.expand_dims(image, 0), repeats=copies, axis=0)
        batch = self.augmentBatch(batch, split)
        return list(tf.unstack(batch, num=copies, axis=0))

    def buildDataset(
        self,
        samples: List[ImageRecord],
        split: SplitName | None = None,
        shuffle: bool = False,
        shuffle_buffer: int = 4480,
        batch_size: int | None = None,
    ) -> tf.data.Dataset:
        if not samples:
            raise ValueError("Cannot build a dataset from an empty list.")

        if batch_size is not None and batch_size <= 0:
            raise ValueError("Batch size must be positive.")

        if shuffle and shuffle_buffer <= 0:
            raise ValueError("Shuffle buffer must be positive.")

        if self._normalization_source is None:
            raise RuntimeError("Normalization must be fitted or loaded before building a dataset.")

        splitMapping = {
            SplitType.TRAINING: "train",
            SplitType.VALIDATION: "val",
            SplitType.TEST: "test"
        }

        if split is None:
            split = splitMapping[samples[0].split]
        if split not in ("train", "val", "test"):
            raise ValueError(f"Invalid dataset split: {split}")
        for record in samples:
            if splitMapping[record.split] != split:
                raise ValueError(
                    f"Data leakage detected: {record.imagePath} "
                    f"belongs to {record.split.name}, "
                    f"but was provided for '{split}'."
                )

        paths = [record.imagePath for record in samples]
        labels = [int(record.label) for record in samples]

        dataset = tf.data.Dataset.from_tensor_slices((paths, labels))

        if shuffle and split != "train":
            raise ValueError("Shuffling is only allowed for training datasets.")

        if shuffle and len(samples) > 1:
            dataset = dataset.shuffle(
                buffer_size=min(shuffle_buffer, len(samples)),
                reshuffle_each_iteration=True,
            )

        dataset = dataset.map(
            lambda path, label: (
                self.preprocess(path),
                tf.one_hot(label, len(TumorClass)),
            ),
            num_parallel_calls=tf.data.AUTOTUNE,
        )
        if batch_size is not None:
            dataset = dataset.batch(batch_size,drop_remainder=False)
        return dataset.prefetch(tf.data.AUTOTUNE)

    def _applyOperators(self, image: tf.Tensor) -> tf.Tensor:
        for operator in self._pipeline:
            image = operator.apply(image)
        return image

    def preprocessBeforeNormalization(self, path: str) -> tf.Tensor:
        key_str = None
        if tf.executing_eagerly():
            if isinstance(path, str):
                key_str = path
            elif isinstance(path, tf.Tensor):
                key_str = path.numpy().decode("utf-8")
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
        if self._normalization_source is None:
            raise RuntimeError("Normalization must be fitted or loaded before use")
        if image.shape.rank not in (3, 4):
            raise ValueError( f"Not expected rank for tensor: {image.shape.rank}")
        if image.shape[-1] is not None and image.shape[-1] != 1:
            raise ValueError(f"Expected a grayscale image!")
        expanded = tf.expand_dims(image, 0) if image.shape.rank == 3 else image
        normalized = self._normalization(expanded)
        return tf.squeeze(normalized, axis=0) if image.shape.rank == 3 else normalized

    def applyOperators(self, image: tf.Tensor) -> tf.Tensor:
        return self._applyOperators(image)

    def augmentBatch(self, images: tf.Tensor, split: SplitName = "train") -> tf.Tensor:
        if split != "train":
            raise ValueError( f"Augmentation is only allowed on training samples, got {split}.")
        if images.shape.rank != 4:
            raise ValueError(f"Expected a batch of images, got rank {images.shape.rank}.")
        images = self._rotation(images, training=True)
        images = self._translation(images, training=True)
        images = self._zoom(images, training=True)
        return images