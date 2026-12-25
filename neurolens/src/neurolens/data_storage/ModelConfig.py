from __future__ import annotations

from typing import Any, List, Mapping

from neurolens.network.BlockSpecs import ArchitectureSpec


class ModelConfig:
    def __init__(
        self,
        inputWidth: int,
        inputHeight: int,
        classNames: List[str],
        filterCounts: List[int],
        normalizationMean: float,
        normalizationStd: float,
        randomSeed: int,
        epochsTrained: int,
        parameterCount: int,
        architecture: ArchitectureSpec | None = None,
    ):
        self._inputWidth = inputWidth
        self._inputHeight = inputHeight
        self._classNames = classNames
        self._architecture = architecture
        if architecture is not None and not filterCounts:
            self._filterCounts = architecture.filter_counts
        else:
            self._filterCounts = filterCounts
        self._normalizationMean = normalizationMean
        self._normalizationStd = normalizationStd
        self._randomSeed = randomSeed
        self._epochsTrained = epochsTrained
        self._parameterCount = parameterCount

    @property
    def inputWidth(self):
        return self._inputWidth

    @inputWidth.setter
    def inputWidth(self, value):
        self._inputWidth = value

    @property
    def inputHeight(self):
        return self._inputHeight

    @inputHeight.setter
    def inputHeight(self, value):
        self._inputHeight = value

    @property
    def inputChannels(self) -> int:
        return self._architecture.in_channels if self._architecture is not None else 1

    @property
    def classNames(self):
        return self._classNames

    @classNames.setter
    def classNames(self, value):
        self._classNames = value

    @property
    def filterCounts(self):
        return self._filterCounts

    @filterCounts.setter
    def filterCounts(self, value):
        self._filterCounts = value

    @property
    def architecture(self) -> ArchitectureSpec | None:
        return self._architecture

    @architecture.setter
    def architecture(self, value: ArchitectureSpec | None) -> None:
        if value is not None:
            value.validate()
            self._filterCounts = value.filter_counts
        self._architecture = value

    def resolved_architecture(self) -> ArchitectureSpec:
        if self._architecture is not None:
            return self._architecture
        return ArchitectureSpec.from_filter_counts(self._filterCounts)

    @property
    def normalizationMean(self):
        return self._normalizationMean

    @normalizationMean.setter
    def normalizationMean(self, value):
        self._normalizationMean = value

    @property
    def normalizationStd(self):
        return self._normalizationStd

    @normalizationStd.setter
    def normalizationStd(self, value):
        self._normalizationStd = value

    @property
    def randomSeed(self):
        return self._randomSeed

    @randomSeed.setter
    def randomSeed(self, value):
        self._randomSeed = value

    @property
    def epochsTrained(self):
        return self._epochsTrained

    @epochsTrained.setter
    def epochsTrained(self, value):
        self._epochsTrained = value

    @property
    def parameterCount(self):
        return self._parameterCount

    @parameterCount.setter
    def parameterCount(self, value):
        self._parameterCount = value

    def validate(self) -> bool:
        if (
            self._inputWidth <= 0
            or self._inputHeight <= 0
            or not self._classNames
        ):
            return False
        if self._architecture is not None:
            try:
                self._architecture.validate()
            except (TypeError, ValueError):
                return False
            return True
        return bool(self._filterCounts) and all(
            isinstance(f, int) and not isinstance(f, bool) and f > 0
            for f in self._filterCounts
        )

    def to_dict(self) -> dict[str, Any]:
        data: dict[str, Any] = {
            "inputWidth": self._inputWidth,
            "inputHeight": self._inputHeight,
            "classNames": list(self._classNames),
            "filterCounts": list(self._filterCounts),
            "normalizationMean": self._normalizationMean,
            "normalizationStd": self._normalizationStd,
            "randomSeed": self._randomSeed,
            "epochsTrained": self._epochsTrained,
            "parameterCount": self._parameterCount,
        }
        if self._architecture is not None:
            data["architecture"] = self._architecture.to_dict()
        return data

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ModelConfig:
        arch_raw = data.get("architecture")
        arch = ArchitectureSpec.from_dict(arch_raw) if arch_raw is not None else None
        filter_counts = data.get("filterCounts")
        if filter_counts is None and arch is not None:
            filter_counts = arch.filter_counts
        return cls(
            inputWidth=data["inputWidth"],
            inputHeight=data["inputHeight"],
            classNames=list(data["classNames"]),
            filterCounts=list(filter_counts or []),
            normalizationMean=data["normalizationMean"],
            normalizationStd=data["normalizationStd"],
            randomSeed=data["randomSeed"],
            epochsTrained=data["epochsTrained"],
            parameterCount=data["parameterCount"],
            architecture=arch,
        )