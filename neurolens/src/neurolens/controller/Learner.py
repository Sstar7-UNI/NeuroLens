from __future__ import annotations

import math
import os
import time
from typing import TYPE_CHECKING, Callable

import numpy as np
import tensorflow as tf
from tensorflow import keras

from neurolens.data_storage.ModelConfig import ModelConfig
from neurolens.data_storage.ModelRepository import ModelRepository
from neurolens.network.BlockSpecs import ArchitectureSpec
from neurolens.network.CNNClassifier import CNNClassifier
from neurolens.preprocessing.ImagePreprocessor import ImagePreprocessor
from neurolens.results.TrainingReport import TrainingReport

if TYPE_CHECKING:
    from neurolens.controller.TrainingConfig import TrainingConfig

SHUFFLE_BUFFER = 4480
BALANCE_MACRO_WEIGHT = 0.70
BALANCE_MIN_WEIGHT = 0.30

ModelBuilderFn = Callable[[ModelConfig, ArchitectureSpec, "TrainingConfig", float], keras.Model]


class EpochTimer(keras.callbacks.Callback):
    def __init__(self):
        super().__init__()
        self.durationMs = []
        self._start = 0.0

    def on_train_begin(self, logs=None):
        self.durationMs = []
        self._start = 0.0

    def on_epoch_begin(self, epoch, logs=None):
        self._start = time.perf_counter()

    def on_epoch_end(self, epoch, logs=None):
        if self._start:
            self.durationMs.append((time.perf_counter() - self._start) * 1000.0)


class EmaBalancedF1(keras.callbacks.Callback):
    def __init__(
        self,
        validationDataset,
        classCount: int,
        lossFn,
        alpha: float = 0.4,
        macroWeight: float = BALANCE_MACRO_WEIGHT,
        minWeight: float = BALANCE_MIN_WEIGHT,
    ):
        super().__init__()
        self._dataset = validationDataset
        self._classCount = classCount
        self._lossFn = lossFn
        self._alpha = alpha
        self._macroWeight = macroWeight
        self._minWeight = minWeight
        self._ema = None

    def on_train_begin(self, logs=None):
        self._ema = None

    def on_epoch_end(self, epoch, logs=None):
        if logs is None:
            return

        allLogits = []
        allOneHot = []
        for batchImages, batchLabels in self._dataset:
            allLogits.append(self.model(batchImages, training=False).numpy())
            allOneHot.append(batchLabels.numpy())

        logits = np.concatenate(allLogits, axis=0)
        oneHotLabels = np.concatenate(allOneHot, axis=0)
        labels = np.argmax(oneHotLabels, axis=1)
        predictions = np.argmax(logits, axis=1)
        logs["val_loss"] = float(self._lossFn(oneHotLabels, logits).numpy())

        matrix = np.zeros((self._classCount, self._classCount), dtype=np.int64)
        np.add.at(matrix, (labels, predictions), 1)

        tp = np.diag(matrix).astype(np.float64)
        fp = matrix.sum(axis=0).astype(np.float64) - tp
        fn = matrix.sum(axis=1).astype(np.float64) - tp
        denom = 2.0 * tp + fp + fn
        perClass = np.divide(2.0 * tp, denom, out=np.zeros_like(tp), where=denom > 0.0)

        macroF1 = float(np.mean(perClass))
        minF1 = float(np.min(perClass))
        balanced = self._macroWeight * macroF1 + self._minWeight * minF1
        self._ema = (
            balanced
            if self._ema is None
            else self._alpha * balanced + (1.0 - self._alpha) * self._ema
        )

        logs["val_macro_f1"] = macroF1
        logs["val_min_class_f1"] = minF1
        logs["val_ema_balanced_f1"] = float(self._ema)


class Learner:
    def __init__(
        self,
        config: TrainingConfig,
        modelConfig: ModelConfig,
        preprocessor: ImagePreprocessor,
        repository: ModelRepository,
        *,
        architecture: ArchitectureSpec | None = None,
        modelBuilder: ModelBuilderFn | None = None,
        overrideHeadDropout: bool = False,
    ):
        self._config = config
        self._modelConfig = modelConfig
        self._preprocessor = preprocessor
        self._repository = repository
        self._architecture = architecture
        self._modelBuilder = modelBuilder
        self._overrideHeadDropout = bool(overrideHeadDropout)
        self._timer = EpochTimer()
        self._model = None
        self._on_phase = None

    @property
    def _classCount(self) -> int:
        if not self._modelConfig.classNames:
            raise ValueError("modelConfig.classNames must not be empty.")
        return len(self._modelConfig.classNames)

    def _emit_phase(self, event: str, **info) -> None:
        cb = getattr(self, "_on_phase", None)
        if callable(cb):
            cb(event, info)

    def _buildModel(self, l2: float) -> keras.Model:
        arch = (
            self._architecture
            if self._architecture is not None
            else self._modelConfig.resolved_architecture()
        )
        arch.validate()

        if self._modelBuilder is not None:
            return self._modelBuilder(self._modelConfig, arch, self._config, l2)

        # Let a pinned head.dropout_rate win unless overrideHeadDropout=True.
        dropout = (
            self._config.dropoutRate
            if (self._overrideHeadDropout or arch.head.dropout_rate is None)
            else None
        )
        activation = getattr(self._config, "activation", None)
        return CNNClassifier(
            self._modelConfig,
            architecture=arch,
            dropoutRate=dropout,
            activation=activation,
            l2=l2,
        )

    def train(self, split) -> TrainingReport:
        cfg = self._config
        keras.utils.set_random_seed(cfg.seed)
        trainSamples = split.getTrainingSet()
        validationSamples = split.getValidationSet()
        if not trainSamples or not validationSamples:
            raise ValueError("Training and validation splits must both be non-empty")

        trainPaths = {os.path.realpath(r.imagePath) for r in trainSamples}
        valPaths = {os.path.realpath(r.imagePath) for r in validationSamples}
        overlap = trainPaths & valPaths
        if overlap:
            raise ValueError(f"Train/val path overlap detected: {len(overlap)} files")

        getTest = getattr(split, "getTestSet", None)
        if callable(getTest):
            testPaths = {os.path.realpath(r.imagePath) for r in (getTest() or [])}
            testOverlap = (trainPaths | valPaths) & testPaths
            if testOverlap:
                raise ValueError(f"Test set leaked into train/val: {len(testOverlap)} files")

        nTrain = len(trainSamples)
        nVal = len(validationSamples)
        batchSize = cfg.batchSize
        useAugmentation = cfg.useAugmentation
        copiesPerImage = cfg.augmentation.copiesPerImage if useAugmentation else 0
        examplesPerEpoch = nTrain * (1 + copiesPerImage)
        stepsPerEpoch = math.ceil(examplesPerEpoch / batchSize)
        print(
            f"[TRAIN] N_train={nTrain} | N_val={nVal} | "
            f"B={batchSize} | augmentation={useAugmentation} | "
            f"K={copiesPerImage} | examples={examplesPerEpoch} | "
            f"steps={stepsPerEpoch}",
            flush=True,
        )

        normalizationStart = time.perf_counter()
        self._preprocessor.fitNormalization(trainSamples)
        print(f"[PERF] Normalization: {time.perf_counter() - normalizationStart:.2f}s", flush=True)

        datasetStart = time.perf_counter()
        trainDataset = self.buildOptimizedTrainingDataset(trainSamples)
        trainDataset = trainDataset.apply(tf.data.experimental.assert_cardinality(stepsPerEpoch))
        print(f"[PERF] Dataset construction: {time.perf_counter() - datasetStart:.2f}s", flush=True)

        validationDataset = self._preprocessor.buildDataset(validationSamples,split="val")
        validationDataset = validationDataset.batch(cfg.batchSize).prefetch(tf.data.AUTOTUNE)

        t_compile = time.perf_counter()
        l2 = 0.0 if cfg.decoupledDecay else cfg.weightDecay
        model = self._buildModel(l2)
        lossFn = self.buildLoss()
        totalSteps = cfg.epochs * stepsPerEpoch
        model.compile(
            optimizer=self.buildOptimizer(totalSteps),
            loss=lossFn,
            steps_per_execution=16,
            metrics=[keras.metrics.F1Score(average="macro", name="macro_f1")],
        )
        classWeights = self.computeClassWeights(trainSamples) or None

        callbacks = [
            EmaBalancedF1(
                validationDataset,
                self._classCount,
                lossFn=lossFn,
                alpha=cfg.emaAlpha,
            ),
            self.buildEarlyStopping(),
            self.buildCheckpoint(),
            self._timer,
        ]
        self._emit_phase("compile_end", duration_s=time.perf_counter() - t_compile)

        self._emit_phase("fit_start", epochs=cfg.epochs)
        t_fit = time.perf_counter()
        history = model.fit(
            trainDataset,
            epochs=cfg.epochs,
            callbacks=callbacks,
            class_weight=classWeights,
            shuffle=False,
            verbose=1,
        )
        self._emit_phase(
            "fit_end",
            duration_s=time.perf_counter() - t_fit,
            epochs_completed=len(history.history["loss"]),
        )

        report = self.toReport(history)
        self._model = model
        if isinstance(model, CNNClassifier):
            self._modelConfig.architecture = model.architecture
        self._modelConfig.epochsTrained = report.bestEpoch + 1
        self._modelConfig.parameterCount = int(model.count_params())
        self._modelConfig.normalizationMean = self._normalizationMean()
        self._modelConfig.normalizationStd = self._normalizationStd()
        self._repository.saveConfig(self._modelConfig)
        return report

    def buildOptimizer(self, totalSteps: int):
        schedule = keras.optimizers.schedules.CosineDecay(
            initial_learning_rate=self._config.learningRate,
            decay_steps=max(totalSteps, 1),
            alpha=0.01,
        )
        if self._config.decoupledDecay:
            return keras.optimizers.AdamW(
                learning_rate=schedule,
                weight_decay=self._config.weightDecay,
                clipnorm=1.0,
            )
        return keras.optimizers.Adam(learning_rate=schedule, clipnorm=1.0)

    def buildLoss(self):
        return keras.losses.CategoricalCrossentropy(from_logits=True)

    def buildEarlyStopping(self):
        return keras.callbacks.EarlyStopping(
            monitor="val_ema_balanced_f1",
            mode="max",
            min_delta=0.0,
            patience=self._config.patience,
            start_from_epoch=10,
            restore_best_weights=True,
        )

    def _getCheckpointPath(self):
        getter = getattr(self._repository, "getCheckpointPath", None)
        if callable(getter):
            checkpointPath = getter()
        else:
            checkpointPath = None
            for attribute in (
                "_checkpoint", "_checkpointPath", "_checkpoint_path",
                "checkpointPath", "checkpoint_path", "checkpoint",
                "_weightsPath", "_weights_path", "weightsPath", "weights_path",
            ):
                value = getattr(self._repository, attribute, None)
                if value is not None and not callable(value):
                    checkpointPath = value
                    break
        if checkpointPath is None:
            raise AttributeError("ModelRepository must expose its checkpoint path")

        checkpointPath = os.fspath(checkpointPath)
        parent = os.path.dirname(checkpointPath)
        if parent:
            os.makedirs(parent, exist_ok=True)
        return checkpointPath

    def buildCheckpoint(self):
        return keras.callbacks.ModelCheckpoint(
            filepath=self._getCheckpointPath(),
            monitor="val_ema_balanced_f1",
            mode="max",
            save_best_only=True,
            save_weights_only=True,
        )

    def computeClassWeights(self, samples):
        if not getattr(self._config, "useClassWeights", False):
            return {}
        classCount = self._classCount
        counts = {i: 0 for i in range(classCount)}
        for sample in samples:
            counts[int(sample.label)] += 1
        total = len(samples)
        return {
            i: total / (classCount * count)
            for i, count in counts.items()
            if count > 0
        }

    def toReport(self, history) -> TrainingReport:
        h = history.history
        validationF1 = self._toFloatList(h["val_macro_f1"])
        validationMinClassF1 = self._toFloatList(h["val_min_class_f1"])
        validationEmaBalancedF1 = self._toFloatList(h["val_ema_balanced_f1"])
        bestEpoch = max(
            range(len(validationEmaBalancedF1)),
            key=validationEmaBalancedF1.__getitem__,
        )
        return TrainingReport(
            epochsCompleted=len(validationF1),
            bestEpoch=bestEpoch,
            bestValidationMacroF1=validationF1[bestEpoch],
            trainLoss=self._toFloatList(h["loss"]),
            validationLoss=self._toFloatList(h["val_loss"]),
            validationMacroF1=validationF1,
            epochDurationsMs=self._toFloatList(self._timer.durationMs),
            bestValidationEmaBalancedF1=validationEmaBalancedF1[bestEpoch],
            bestValidationMinClassF1=validationMinClassF1[bestEpoch],
            validationEmaBalancedF1=validationEmaBalancedF1,
            validationMinClassF1=validationMinClassF1,
        )

    @staticmethod
    def _toFloatList(values):
        return [float(value) for value in values]

    def _normalizationMean(self) -> float:
        flat = tf.reshape(self._preprocessor.normalization.mean, [-1])
        if int(tf.size(flat).numpy()) != 1:
            raise ValueError("Scalar ModelConfig mean cannot store multi-channel stats.")
        return float(flat[0].numpy())

    def _normalizationStd(self) -> float:
        flat = tf.reshape(self._preprocessor.normalization.variance, [-1])
        if int(tf.size(flat).numpy()) != 1:
            raise ValueError("Scalar ModelConfig std cannot store multi-channel stats.")
        return math.sqrt(max(float(flat[0].numpy()), keras.backend.epsilon()))

    def buildTrainingSource(self, samples) -> tf.data.Dataset:
        paths = [record.imagePath for record in samples]
        labels = [int(record.label) for record in samples]
        return tf.data.Dataset.from_tensor_slices((paths, labels))

    def decodeTrainingSource(self, dataset: tf.data.Dataset) -> tf.data.Dataset:
        return dataset.map(
            lambda path, label: (self._preprocessor.decode(path), label),
            num_parallel_calls=tf.data.AUTOTUNE,
        )

    def applyTrainingOperators(self, dataset: tf.data.Dataset) -> tf.data.Dataset:
        return dataset.map(
            lambda image, label: (self._preprocessor.applyOperators(image), label),
            num_parallel_calls=1,
            deterministic=True,
        )

    def normalizeTrainingSource(self, dataset: tf.data.Dataset) -> tf.data.Dataset:
        return dataset.map(
            lambda image, label: (self._preprocessor.normalize(image), label),
            num_parallel_calls=1,
            deterministic=True,
        )

    def buildPreprocessedTrainingDataset(self, samples) -> tf.data.Dataset:
        dataset = self.buildTrainingSource(samples)
        dataset = self.decodeTrainingSource(dataset)
        dataset = self.applyTrainingOperators(dataset)
        dataset = self.normalizeTrainingSource(dataset)
        dataset = dataset.cache()
        return dataset.shuffle(
            buffer_size=len(samples),
            seed=self._config.seed,
            reshuffle_each_iteration=True,
        )

    def expandTrainingBatch(self, images: tf.Tensor, labels: tf.Tensor, copyIndex: tf.Tensor):
        return tf.cond(
            tf.equal(copyIndex, 0),
            lambda: (images, labels),
            lambda: (self._preprocessor.augmentBatch(images), labels),
        )

    def buildAugmentedBlockDataset(
        self, images: tf.Tensor, labels: tf.Tensor, copiesPerImage: int
    ) -> tf.data.Dataset:
        return (
            tf.data.Dataset.range(copiesPerImage + 1)
            .map(
                lambda index: self.expandTrainingBatch(images, labels, index),
                num_parallel_calls=1,
                deterministic=True,
            )
        )

    def buildAugmentedTrainingBlocks(self, samples) -> tf.data.Dataset:
        dataset = self.buildPreprocessedTrainingDataset(samples)
        cfg = self._config
        copiesPerImage = cfg.augmentation.copiesPerImage if cfg.useAugmentation else 0
        blockSize = min(32, cfg.batchSize)
        return dataset.batch(blockSize, drop_remainder=False).flat_map(
            lambda images, labels: self.buildAugmentedBlockDataset(
                images, labels, copiesPerImage
            )
        )

    def unbatchTrainingBlocks(self, dataset: tf.data.Dataset) -> tf.data.Dataset:
        return dataset.unbatch()

    def shuffleTrainingExamples(
        self, dataset: tf.data.Dataset, bufferSize: int = SHUFFLE_BUFFER
    ) -> tf.data.Dataset:
        return dataset.shuffle(
            buffer_size=max(bufferSize, 1),
            seed=self._config.seed + 1,
            reshuffle_each_iteration=True,
        )

    def batchTrainingExamples(self, dataset: tf.data.Dataset) -> tf.data.Dataset:
        return dataset.batch(self._config.batchSize, drop_remainder=False)

    def prefetchTrainingBatches(self, dataset: tf.data.Dataset) -> tf.data.Dataset:
        return dataset.prefetch(tf.data.AUTOTUNE)

    def buildOptimizedTrainingDataset(self, samples) -> tf.data.Dataset:
        cfg = self._config
        copiesPerImage = cfg.augmentation.copiesPerImage if cfg.useAugmentation else 0
        examplesPerEpoch = len(samples) * (1 + copiesPerImage)
        dataset = self.buildAugmentedTrainingBlocks(samples)
        dataset = self.unbatchTrainingBlocks(dataset)
        dataset = self.shuffleTrainingExamples(dataset, bufferSize=examplesPerEpoch)
        classCount = self._classCount
        dataset = dataset.map(
            lambda image, label: (image, tf.one_hot(label, classCount)),
            num_parallel_calls=1,
            deterministic=True,
        )
        dataset = self.batchTrainingExamples(dataset)
        return self.prefetchTrainingBatches(dataset)