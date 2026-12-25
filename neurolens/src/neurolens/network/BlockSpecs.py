from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any


_VALID_NORMS = ("batch", "layer", "none")
_VALID_POOLS = ("max", "avg", "none")
_VALID_PADDINGS = ("same", "valid")
_VALID_HEAD_POOLINGS = ("gap", "gmp", "flatten")
_VALID_RESIDUAL_PROJECTIONS = ("auto", "1x1", "none")


@dataclass(frozen=True)
class ConvStageSpec:
    filters: int
    num_convs: int = 1
    kernel_size: int = 3
    strides: int = 1
    padding: str = "same"
    dilation_rate: int = 1
    norm: str = "batch"
    activation: str | None = None
    pool: str = "max"
    pool_size: int = 2
    pool_strides: int | None = None
    depthwise_separable: bool = False
    se_ratio: float = 0.0
    l2: float | None = None
    use_bias: bool | None = None
    spatial_dropout_rate: float = 0.0
    use_residual: bool = False
    residual_projection: str = "auto"

    def validate(self) -> None:
        if isinstance(self.filters, bool) or not isinstance(self.filters, int) or self.filters < 1:
            raise ValueError(f"filters must be a positive int, got {self.filters!r}.")
        if isinstance(self.num_convs, bool) or not isinstance(self.num_convs, int) or self.num_convs < 1:
            raise ValueError(f"num_convs must be a positive int, got {self.num_convs!r}.")
        if isinstance(self.kernel_size, bool) or not isinstance(self.kernel_size, int) or self.kernel_size < 1:
            raise ValueError(f"kernel_size must be a positive int, got {self.kernel_size!r}.")
        if isinstance(self.strides, bool) or not isinstance(self.strides, int) or self.strides < 1:
            raise ValueError(f"strides must be a positive int, got {self.strides!r}.")
        if self.padding not in _VALID_PADDINGS:
            raise ValueError(f"padding must be one of {_VALID_PADDINGS}, got {self.padding!r}.")
        if isinstance(self.dilation_rate, bool) or not isinstance(self.dilation_rate, int) or self.dilation_rate < 1:
            raise ValueError(f"dilation_rate must be a positive int, got {self.dilation_rate!r}.")
        if self.norm not in _VALID_NORMS:
            raise ValueError(f"norm must be one of {_VALID_NORMS}, got {self.norm!r}.")
        if self.activation is not None and not (isinstance(self.activation, str) and self.activation.strip()):
            raise ValueError(f"activation must be a non-empty str or None, got {self.activation!r}.")
        if self.pool not in _VALID_POOLS:
            raise ValueError(f"pool must be one of {_VALID_POOLS}, got {self.pool!r}.")
        if self.pool != "none":
            if isinstance(self.pool_size, bool) or not isinstance(self.pool_size, int) or self.pool_size < 1:
                raise ValueError(f"pool_size must be a positive int, got {self.pool_size!r}.")
            if self.pool_strides is not None and (
                isinstance(self.pool_strides, bool)
                or not isinstance(self.pool_strides, int)
                or self.pool_strides < 1
            ):
                raise ValueError(f"pool_strides must be a positive int or None, got {self.pool_strides!r}.")
        if not isinstance(self.depthwise_separable, bool):
            raise ValueError(
                f"depthwise_separable must be a bool, got {self.depthwise_separable!r}."
            )
        if (
            isinstance(self.se_ratio, bool)
            or not isinstance(self.se_ratio, (int, float))
            or not math.isfinite(self.se_ratio)
            or not (0.0 <= self.se_ratio <= 1.0)
        ):
            raise ValueError(
                f"se_ratio must be a float in [0.0, 1.0], got {self.se_ratio!r}."
            )
        if self.l2 is not None and (
            isinstance(self.l2, bool)
            or not isinstance(self.l2, (int, float))
            or not math.isfinite(self.l2)
            or self.l2 < 0.0
        ):
            raise ValueError(f"l2 must be a finite non-negative float or None, got {self.l2!r}.")
        if self.use_bias is not None and not isinstance(self.use_bias, bool):
            raise ValueError(f"use_bias must be a bool or None, got {self.use_bias!r}.")
        if (
            isinstance(self.spatial_dropout_rate, bool)
            or not isinstance(self.spatial_dropout_rate, (int, float))
            or not math.isfinite(self.spatial_dropout_rate)
            or not (0.0 <= self.spatial_dropout_rate < 1.0)
        ):
            raise ValueError(
                f"spatial_dropout_rate must be a float in [0.0, 1.0), got {self.spatial_dropout_rate!r}."
            )
        if not isinstance(self.use_residual, bool):
            raise ValueError(f"use_residual must be a bool, got {self.use_residual!r}.")
        if self.residual_projection not in _VALID_RESIDUAL_PROJECTIONS:
            raise ValueError(
                f"residual_projection must be one of {_VALID_RESIDUAL_PROJECTIONS}, got {self.residual_projection!r}."
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            "filters": self.filters,
            "num_convs": self.num_convs,
            "kernel_size": self.kernel_size,
            "strides": self.strides,
            "padding": self.padding,
            "dilation_rate": self.dilation_rate,
            "norm": self.norm,
            "activation": self.activation,
            "pool": self.pool,
            "pool_size": self.pool_size,
            "pool_strides": self.pool_strides,
            "depthwise_separable": self.depthwise_separable,
            "se_ratio": self.se_ratio,
            "l2": self.l2,
            "use_bias": self.use_bias,
            "spatial_dropout_rate": self.spatial_dropout_rate,
            "use_residual": self.use_residual,
            "residual_projection": self.residual_projection,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ConvStageSpec:
        spec = cls(
            filters=int(data["filters"]),
            num_convs=int(data.get("num_convs", 1)),
            kernel_size=int(data.get("kernel_size", 3)),
            strides=int(data.get("strides", 1)),
            padding=str(data.get("padding", "same")),
            dilation_rate=int(data.get("dilation_rate", 1)),
            norm=str(data.get("norm", "batch")),
            activation=data.get("activation", None),
            pool=str(data.get("pool", "max")),
            pool_size=int(data.get("pool_size", 2)),
            pool_strides=(
                int(data["pool_strides"]) if data.get("pool_strides") is not None else None
            ),
            depthwise_separable=bool(data.get("depthwise_separable", False)),
            se_ratio=float(data.get("se_ratio", 0.0)),
            l2=float(data["l2"]) if data.get("l2") is not None else None,
            use_bias=data.get("use_bias", None),
            spatial_dropout_rate=float(data.get("spatial_dropout_rate", 0.0)),
            use_residual=bool(data.get("use_residual", False)),
            residual_projection=str(data.get("residual_projection", "auto")),
        )
        spec.validate()
        return spec


@dataclass(frozen=True)
class HeadSpec:
    pooling: str = "gap"
    hidden_units: tuple[int, ...] = ()
    norm: str = "none"
    activation: str | None = None
    dropout_rate: float = 0.0
    l2: float | None = None

    def validate(self) -> None:
        if self.pooling not in _VALID_HEAD_POOLINGS:
            raise ValueError(
                f"pooling must be one of {_VALID_HEAD_POOLINGS}, got {self.pooling!r}."
            )
        if not isinstance(self.hidden_units, tuple):
            raise ValueError(f"hidden_units must be a tuple of ints, got {self.hidden_units!r}.")
        for u in self.hidden_units:
            if isinstance(u, bool) or not isinstance(u, int) or u < 1:
                raise ValueError(f"Each hidden unit count must be a positive int, got {u!r}.")
        if self.norm not in _VALID_NORMS:
            raise ValueError(f"norm must be one of {_VALID_NORMS}, got {self.norm!r}.")
        if self.activation is not None and not (isinstance(self.activation, str) and self.activation.strip()):
            raise ValueError(f"activation must be a non-empty str or None, got {self.activation!r}.")
        if (
            isinstance(self.dropout_rate, bool)
            or not isinstance(self.dropout_rate, (int, float))
            or not math.isfinite(self.dropout_rate)
            or not (0.0 <= self.dropout_rate < 1.0)
        ):
            raise ValueError(
                f"dropout_rate must be a float in [0.0, 1.0), got {self.dropout_rate!r}."
            )
        if self.l2 is not None and (
            isinstance(self.l2, bool)
            or not isinstance(self.l2, (int, float))
            or not math.isfinite(self.l2)
            or self.l2 < 0.0
        ):
            raise ValueError(f"l2 must be a finite non-negative float or None, got {self.l2!r}.")

    def to_dict(self) -> dict[str, Any]:
        return {
            "pooling": self.pooling,
            "hidden_units": list(self.hidden_units),
            "norm": self.norm,
            "activation": self.activation,
            "dropout_rate": self.dropout_rate,
            "l2": self.l2,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> HeadSpec:
        spec = cls(
            pooling=str(data.get("pooling", "gap")),
            hidden_units=tuple(int(u) for u in data.get("hidden_units", ())),
            norm=str(data.get("norm", "none")),
            activation=data.get("activation", None),
            dropout_rate=float(data.get("dropout_rate", 0.0)),
            l2=float(data["l2"]) if data.get("l2") is not None else None,
        )
        spec.validate()
        return spec


@dataclass(frozen=True)
class ArchitectureSpec:
    blocks: tuple[ConvStageSpec, ...]
    head: HeadSpec = field(default_factory=HeadSpec)
    in_channels: int = 1
    default_conv_activation: str = "relu"
    default_head_activation: str = "relu"
    default_l2: float = 0.0

    @property
    def filter_counts(self) -> list[int]:
        return [b.filters for b in self.blocks]

    def validate(self) -> None:
        if not self.blocks:
            raise ValueError("ArchitectureSpec.blocks must be non-empty.")
        for b in self.blocks:
            b.validate()
        self.head.validate()
        if isinstance(self.in_channels, bool) or not isinstance(self.in_channels, int) or self.in_channels < 1:
            raise ValueError(f"in_channels must be a positive int, got {self.in_channels!r}.")
        if not (isinstance(self.default_conv_activation, str) and self.default_conv_activation.strip()):
            raise ValueError(
                f"default_conv_activation must be a non-empty str, got {self.default_conv_activation!r}."
            )
        if not (isinstance(self.default_head_activation, str) and self.default_head_activation.strip()):
            raise ValueError(
                f"default_head_activation must be a non-empty str, got {self.default_head_activation!r}."
            )
        if (
            isinstance(self.default_l2, bool)
            or not isinstance(self.default_l2, (int, float))
            or not math.isfinite(self.default_l2)
            or self.default_l2 < 0.0
        ):
            raise ValueError(
                f"default_l2 must be a finite non-negative float, got {self.default_l2!r}."
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            "blocks": [b.to_dict() for b in self.blocks],
            "head": self.head.to_dict(),
            "in_channels": self.in_channels,
            "default_conv_activation": self.default_conv_activation,
            "default_head_activation": self.default_head_activation,
            "default_l2": self.default_l2,
        }

    @classmethod
    def from_filter_counts(
        cls, filter_counts: list[int] | tuple[int, ...]
    ) -> ArchitectureSpec:
        counts = list(filter_counts)
        if not counts:
            raise ValueError("filter_counts must be non-empty.")
        blocks = tuple(
            ConvStageSpec(
                filters=int(f),
                pool="max" if i < len(counts) - 1 else "none",
            )
            for i, f in enumerate(counts)
        )
        spec = cls(blocks=blocks)
        spec.validate()
        return spec

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ArchitectureSpec:
        spec = cls(
            blocks=tuple(ConvStageSpec.from_dict(b) for b in data["blocks"]),
            head=HeadSpec.from_dict(data.get("head", {})),
            in_channels=int(data.get("in_channels", 1)),
            default_conv_activation=str(data.get("default_conv_activation", "relu")),
            default_head_activation=str(data.get("default_head_activation", "relu")),
            default_l2=float(data.get("default_l2", 0.0)),
        )
        spec.validate()
        return spec