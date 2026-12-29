from typing import List

from .ImageRecord import ImageRecord
from .SplitType import SplitType


class DatasetSplit:
    def __init__(
            self,
            trainingSamples: list[ImageRecord] | None = None,
            validationSamples: list[ImageRecord] | None = None,
            testSamples: list[ImageRecord] | None = None
    ) -> None:
        self._trainingSamples = (list(trainingSamples)if trainingSamples is not None else [])
        self._validationSamples = (list(validationSamples)if validationSamples is not None else [])
        self._testSamples = (list(testSamples)if testSamples is not None else [])
        self._validatePartition(self._trainingSamples,SplitType.TRAINING)
        self._validatePartition(self._validationSamples,SplitType.VALIDATION)
        self._validatePartition(self._testSamples,SplitType.TEST)

    @staticmethod
    def _validatePartition(samples: list[ImageRecord], expectedSplit: SplitType) -> None:

        for record in samples:
            if not isinstance(record, ImageRecord):
                raise TypeError("Each sample must be an ImageRecord.")
            if record.split != expectedSplit:
                raise ValueError("Invalid partition assignment!")

    def getTrainingSet(self) -> List[ImageRecord]:
        return self._trainingSamples.copy()

    def getValidationSet(self) -> List[ImageRecord]:
        return self._validationSamples.copy()

    def getTestSet(self) -> List[ImageRecord]:
        return self._testSamples.copy()