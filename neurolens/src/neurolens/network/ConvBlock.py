from __future__ import annotations

import inspect
from typing import Any, Callable

import tensorflow as tf
from tensorflow.keras import layers

from neurolens.network.BlockSpecs import ConvStageSpec


def layer_accepts_training(layer: layers.Layer) -> bool:
    """Returns True if layer.call declares a `training` parameter or **kwargs."""
    try:
        sig = inspect.signature(layer.call)
    except (TypeError, ValueError):
        return False
    return (
        "training" in sig.parameters
        or any(p.kind is inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
    )


def _make_norm(norm_type: str, name: str) -> layers.Layer | None:
    if norm_type == "batch":
        return layers.BatchNormalization(name=name)
    if norm_type == "layer":
        return layers.LayerNormalization(name=name)
    return None


def _make_regularizer(l2: float):
    return tf.keras.regularizers.l2(l2 / 2.0) if l2 > 0.0 else None


def _make_conv(
    spec: ConvStageSpec,
    *,
    strides: int,
    reg,
    use_bias: bool,
    name: str,
) -> layers.Layer:
    init = tf.keras.initializers.HeNormal()
    if spec.depthwise_separable:
        return layers.SeparableConv2D(
            filters=spec.filters,
            kernel_size=spec.kernel_size,
            strides=strides,
            padding=spec.padding,
            dilation_rate=spec.dilation_rate,
            use_bias=use_bias,
            depthwise_initializer=init,
            pointwise_initializer=init,
            depthwise_regularizer=reg,
            pointwise_regularizer=reg,
            name=name,
        )
    return layers.Conv2D(
        filters=spec.filters,
        kernel_size=spec.kernel_size,
        strides=strides,
        padding=spec.padding,
        dilation_rate=spec.dilation_rate,
        use_bias=use_bias,
        kernel_initializer=init,
        kernel_regularizer=reg,
        name=name,
    )


class ConvBlock(layers.Layer):
    """Parameterized multi-conv stage supporting norm, residual skip, SE, and pooling."""

    def __init__(
        self,
        spec: ConvStageSpec,
        activation_factory: Callable[..., layers.Layer],
        *,
        activation_spec: Any = None,
        l2: float = 0.0,
        name: str | None = None,
        **kwargs,
    ) -> None:
        super().__init__(name=name, **kwargs)
        spec.validate()
        if l2 < 0.0:
            raise ValueError(f"l2 must be non-negative, got {l2}.")

        self.spec = spec
        self._l2 = float(spec.l2 if spec.l2 is not None else l2)
        self._reg = _make_regularizer(self._l2)
        use_bias = spec.use_bias if spec.use_bias is not None else spec.norm == "none"
        eff_activation = activation_spec if activation_spec is not None else spec.activation

        self._convs: list[layers.Layer] = []
        self._norms: list[layers.Layer | None] = []
        self._acts: list[tuple[layers.Layer, bool]] = []

        for idx in range(spec.num_convs):
            # Apply stage stride only on the first conv (standard ResNet/VGG downsampling).
            conv_stride = spec.strides if idx == 0 else 1
            self._convs.append(
                _make_conv(
                    spec,
                    strides=conv_stride,
                    reg=self._reg,
                    use_bias=use_bias,
                    name=f"{self.name}_conv_{idx}",
                )
            )
            self._norms.append(_make_norm(spec.norm, name=f"{self.name}_norm_{idx}"))
            act = activation_factory(
                eff_activation, name=f"{self.name}_act_{idx}", spatial=True
            )
            self._acts.append((act, layer_accepts_training(act)))

        self._se_gap: layers.Layer | None = None
        self._se_reduce: layers.Layer | None = None
        self._se_expand: layers.Layer | None = None
        self._se_reshape: layers.Layer | None = None
        if spec.se_ratio > 0.0:
            reduced = max(1, int(round(spec.filters * spec.se_ratio)))
            self._se_gap = layers.GlobalAveragePooling2D(name=f"{self.name}_se_gap")
            self._se_reduce = layers.Dense(
                reduced,
                activation="relu",
                kernel_regularizer=self._reg,
                name=f"{self.name}_se_reduce",
            )
            self._se_expand = layers.Dense(
                spec.filters,
                activation="sigmoid",
                kernel_regularizer=self._reg,
                name=f"{self.name}_se_expand",
            )
            self._se_reshape = layers.Reshape(
                (1, 1, spec.filters), name=f"{self.name}_se_reshape"
            )

        self._proj_conv: layers.Layer | None = None
        self._proj_norm: layers.Layer | None = None

        self._spatial_dropout = (
            layers.SpatialDropout2D(
                spec.spatial_dropout_rate, name=f"{self.name}_sdrop"
            )
            if spec.spatial_dropout_rate > 0.0
            else None
        )

        if spec.pool == "max":
            self._pool: layers.Layer | None = layers.MaxPooling2D(
                pool_size=spec.pool_size,
                strides=spec.pool_strides,
                name=f"{self.name}_pool",
            )
        elif spec.pool == "avg":
            self._pool = layers.AveragePooling2D(
                pool_size=spec.pool_size,
                strides=spec.pool_strides,
                name=f"{self.name}_pool",
            )
        else:
            self._pool = None

    def build(self, input_shape) -> None:
        shape = tf.TensorShape(input_shape)
        if shape.rank != 4 or shape[-1] is None:
            raise ValueError(
                f"ConvBlock '{self.name}' expects rank-4 input with defined channels, got {shape}."
            )
        in_channels = int(shape[-1])
        if self.spec.use_residual:
            shape_changed = (in_channels != self.spec.filters) or (self.spec.strides != 1)
            if self.spec.residual_projection == "none" and shape_changed:
                raise ValueError(
                    f"ConvBlock '{self.name}': residual_projection='none' requires "
                    f"in_channels ({in_channels}) == filters ({self.spec.filters}) and strides == 1."
                )
            needs_proj = (
                self.spec.residual_projection == "1x1"
                or (self.spec.residual_projection == "auto" and shape_changed)
            )
            if needs_proj:
                self._proj_conv = layers.Conv2D(
                    filters=self.spec.filters,
                    kernel_size=1,
                    strides=self.spec.strides,
                    padding="same",
                    use_bias=(self.spec.norm == "none"),
                    kernel_initializer=tf.keras.initializers.HeNormal(),
                    kernel_regularizer=self._reg,
                    name=f"{self.name}_proj_conv",
                )
                self._proj_norm = _make_norm(
                    self.spec.norm, name=f"{self.name}_proj_norm"
                )
        super().build(input_shape)

    @staticmethod
    def _apply_act(
        act_entry: tuple[layers.Layer, bool], x: tf.Tensor, training: bool
    ) -> tf.Tensor:
        act, needs_training = act_entry
        return act(x, training=training) if needs_training else act(x)

    def call(self, inputs: tf.Tensor, training: bool = False) -> tf.Tensor:
        residual = inputs
        x = inputs
        last_idx = len(self._convs) - 1

        for idx, (conv, norm, act_entry) in enumerate(
            zip(self._convs, self._norms, self._acts)
        ):
            x = conv(x)
            if norm is not None:
                x = norm(x, training=training)
            if self.spec.use_residual and idx == last_idx:
                continue
            x = self._apply_act(act_entry, x, training)

        if self._se_gap is not None:
            se = self._se_gap(x)
            se = self._se_reduce(se)
            se = self._se_expand(se)
            se = self._se_reshape(se)
            x = x * se

        if self.spec.use_residual:
            if self._proj_conv is not None:
                residual = self._proj_conv(residual)
            if self._proj_norm is not None:
                residual = self._proj_norm(residual, training=training)
            x = x + residual
            x = self._apply_act(self._acts[last_idx], x, training)

        if self._spatial_dropout is not None:
            x = self._spatial_dropout(x, training=training)
        if self._pool is not None:
            x = self._pool(x)
        return x

    def outputChannels(self) -> int:
        return self.spec.filters