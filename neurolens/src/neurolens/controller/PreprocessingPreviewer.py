import random
from typing import Dict, List, Optional

from .AugmentationConfig import AugmentationConfig
from ..data_management.DatasetSplit import DatasetSplit
from ..data_management.ImageRecord import ImageRecord
from ..data_management.TumorClass import TumorClass
from ..preprocessing.ImagePreprocessor import ImagePreprocessor
from ..results.PreprocessingPreview import PreprocessingPreview
from ..results.PreviewSample import PreviewSample


class PreprocessingPreviewer:
    def __init__(self, preprocessor: ImagePreprocessor):
        self._preprocessor: ImagePreprocessor = preprocessor
        self._config: Optional[AugmentationConfig] = None
        self._pendingByClass: Dict[TumorClass, List[ImageRecord]] = {}
        self._batchIndex: int = 0
        self.current: Optional[PreprocessingPreview] = None

    def start(
        self,
        split: DatasetSplit,
        config: AugmentationConfig,
    ) -> Optional[PreprocessingPreview]:
        if config.imagesPerClass <= 0:
            raise ValueError("imagesPerClass must be greater than 0")
        if self.current is not None:
            self.current.release()
            self.current = None

        self._config = config
        rng = random.Random(config.seed)
        self._pendingByClass = {c: [] for c in TumorClass}
        for r in split.getTrainingSet():
            self._pendingByClass[r.label].append(r)
        for items in self._pendingByClass.values():
            rng.shuffle(items)

        self._batchIndex = 0
        return self.next()

    def next(self) -> Optional[PreprocessingPreview]:
        if self._config is None or not any(self._pendingByClass.values()):
            return None
        if self.current is not None:
            self.current.release()

        n = self._config.imagesPerClass
        copies = max(0, self._config.copiesPerImage)
        samples: List[PreviewSample] = []

        for items in self._pendingByClass.values():
            take = items[:n]
            del items[:n]

            for r in take:
                original = self._preprocessor.decode(r.imagePath)
                filtered = self._preprocessor.applyOperators(original)
                preprocessed = self._preprocessor.normalize(filtered)
                augmented = self._preprocessor.augment(preprocessed, copies)
                samples.append(
                    PreviewSample(
                        r.imagePath,
                        r.label,
                        original,
                        preprocessed,
                        augmented,
                    )
                )

        self.current = PreprocessingPreview(self._batchIndex, samples)
        self._batchIndex += 1
        return self.current