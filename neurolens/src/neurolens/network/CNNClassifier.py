from __future__ import annotations

import inspect
from dataclasses import replace
from typing import Callable

import tensorflow as tf
from neurolens.data_storage.ModelConfig import ModelConfig
from neurolens.network.Activations import build_registered_activation, resolve_alias
from neurolens.network.BlockSpecs import ArchitectureSpec
from neurolens.network.ConvBlock import (
    ConvBlock,
    _make_norm,
    _make_regularizer,
    layer_accepts_training,
)

ActivationSpecType = (
    str
    | Callable[..., tf.Tensor]
    | tf.keras.layers.Layer
    | tuple[
        str | Callable[..., tf.Tensor] | tf.keras.layers.Layer,
        str | Callable[..., tf.Tensor] | tf.keras.layers.Layer,
    ]
)


@tf.keras.utils.register_keras_serializable()
class CSineLU(tf.keras.layers.Layer):

    def __init__(
        self,
        p_init: float = 0.75,
        w_init: float = 2.0,
        **kwargs,
    ) -> None:
        super().__init__(**kwargs)
        self.p_init = float(p_init)
        self.w_init = float(w_init)
        self.p = None
        self.w = None

    def build(self, input_shape) -> None:
        input_shape = tf.TensorShape(input_shape)
        if input_shape.rank is None or input_shape.rank < 1 or input_shape[-1] is None:
            raise ValueError(
                f"CSineLU requires a defined last (channel) dimension, got input_shape={input_shape}."
            )
        channels = int(input_shape[-1])
        self.p = self.add_weight(
            name="p",
            shape=(channels,),
            initializer=tf.keras.initializers.Constant(self.p_init),
            constraint=lambda v: tf.clip_by_value(v, 0.0, 1.0),
            trainable=True,
        )
        self.w = self.add_weight(
            name="w",
            shape=(channels,),
            initializer=tf.keras.initializers.Constant(self.w_init),
            trainable=True,
        )
        super().build(input_shape)

    def call(self, inputs: tf.Tensor) -> tf.Tensor:
        orig_dtype = inputs.dtype
        x = tf.cast(inputs, tf.float32)
        p = tf.cast(self.p, tf.float32)
        w = tf.cast(self.w, tf.float32)

        x_pos = tf.nn.relu(x)
        x_neg = tf.minimum(x, 0.0)

        xw = x_neg * w
        small_xw = tf.abs(xw) < 1e-3
        safe_w = tf.where(small_xw, tf.ones_like(xw), w)
        sin_over_w = tf.where(
            small_xw,
            x_neg * (1.0 - (xw * xw) / 6.0),
            tf.math.sin(xw) / safe_w,
        )

        neg_branch = x_neg * (1.0 - p) + p * sin_over_w
        return tf.cast(x_pos + neg_branch, orig_dtype)

    def get_config(self) -> dict:
        cfg = super().get_config()
        cfg.update({"p_init": self.p_init, "w_init": self.w_init})
        return cfg


@tf.keras.utils.register_keras_serializable()
class ParametricSwish(tf.keras.layers.Layer):
    """Channel-wise parameterized Swish activation: f(x) = x * sigmoid(beta * x)."""

    def __init__(
        self,
        beta_init: float = 1.0,
        trainable_beta: bool = True,
        **kwargs,
    ) -> None:
        super().__init__(**kwargs)
        self.beta_init = float(beta_init)
        self.trainable_beta = bool(trainable_beta)
        self.beta = None

    def build(self, input_shape) -> None:
        input_shape = tf.TensorShape(input_shape)
        if input_shape.rank is None or input_shape.rank < 1 or input_shape[-1] is None:
            raise ValueError(
                f"ParametricSwish requires a defined last (channel) dimension, got input_shape={input_shape}."
            )
        channels = int(input_shape[-1])
        self.beta = self.add_weight(
            name="beta",
            shape=(channels,),
            initializer=tf.keras.initializers.Constant(self.beta_init),
            trainable=self.trainable_beta,
        )
        super().build(input_shape)

    def call(self, inputs: tf.Tensor) -> tf.Tensor:
        orig_dtype = inputs.dtype
        x = tf.cast(inputs, tf.float32)
        b = tf.cast(self.beta, tf.float32)
        return tf.cast(x * tf.math.sigmoid(b * x), orig_dtype)

    def get_config(self) -> dict:
        cfg = super().get_config()
        cfg.update(
            {
                "beta_init": self.beta_init,
                "trainable_beta": self.trainable_beta,
            }
        )
        return cfg


def _make_leaky_relu(slope: float, name: str) -> tf.keras.layers.Layer:
    params = inspect.signature(tf.keras.layers.LeakyReLU.__init__).parameters
    if "negative_slope" in params:
        return tf.keras.layers.LeakyReLU(negative_slope=float(slope), name=name)
    return tf.keras.layers.LeakyReLU(alpha=float(slope), name=name)


def _celu_fn(x: tf.Tensor) -> tf.Tensor:
    return tf.maximum(x, 0.0) + tf.minimum(0.0, tf.exp(tf.minimum(x, 0.0)) - 1.0)


def _mish_fn(x: tf.Tensor) -> tf.Tensor:
    return x * tf.math.tanh(tf.math.softplus(x))


class CNNClassifier(tf.keras.Model):

    def __init__(
        self,
        config: ModelConfig,
        architecture: ArchitectureSpec | None = None,
        dropoutRate: float | None = None,
        activation: ActivationSpecType | None = None,
        l2: float | None = None,
        **kwargs,
    ) -> None:
        super().__init__(**kwargs)
        if not config.classNames:
            raise ValueError("config.classNames must not be empty.")

        self.config = config
        self.num_classes = len(config.classNames)

        base_arch = (
            architecture
            if architecture is not None
            else config.resolved_architecture()
        )
        base_arch.validate()

        if activation is not None:
            if isinstance(activation, (tuple, list)):
                if len(activation) != 2:
                    raise ValueError(
                        "activation tuple must contain exactly (conv_activation, head_activation)"
                    )
                conv_act_override, head_act_override = activation[0], activation[1]
            else:
                conv_act_override, head_act_override = activation, activation
        else:
            conv_act_override = base_arch.default_conv_activation
            head_act_override = base_arch.default_head_activation

        self.activation_spec = activation if activation is not None else (
            conv_act_override,
            head_act_override,
        )
        self.conv_activation_name = self._describe_activation(conv_act_override)
        self.head_activation_name = self._describe_activation(head_act_override)
        self.activation_name = (
            self.conv_activation_name
            if self.conv_activation_name == self.head_activation_name
            else f"{self.conv_activation_name}+{self.head_activation_name}"
        )

        eff_l2 = float(base_arch.default_l2 if l2 is None else l2)
        if eff_l2 < 0.0:
            raise ValueError(f"l2 must be non-negative, got {eff_l2}.")
        self.l2 = eff_l2

        eff_head_dropout = (
            float(dropoutRate)
            if dropoutRate is not None
            else (
                float(base_arch.head.dropout_rate)
                if base_arch.head.dropout_rate is not None
                else 0.2
            )
        )
        self.dropout_rate = eff_head_dropout

        # Persist resolved JSON-serializable defaults onto self.architecture for exact reload.
        resolved_head = replace(
            base_arch.head,
            dropout_rate=eff_head_dropout,
            l2=base_arch.head.l2,
        )
        self.architecture = replace(
            base_arch,
            head=resolved_head,
            default_conv_activation=(
                conv_act_override
                if isinstance(conv_act_override, str)
                else base_arch.default_conv_activation
            ),
            default_head_activation=(
                head_act_override
                if isinstance(head_act_override, str)
                else base_arch.default_head_activation
            ),
            default_l2=eff_l2,
        )
        self.architecture.validate()

        self._stages: list[ConvBlock] = []
        for idx, stage_spec in enumerate(self.architecture.blocks):
            stage_act = (
                stage_spec.activation
                if stage_spec.activation is not None
                else conv_act_override
            )
            self._stages.append(
                ConvBlock(
                    spec=stage_spec,
                    activation_factory=self._build_activation_layer,
                    activation_spec=stage_act,
                    l2=eff_l2,
                    name=f"stage_{idx}",
                )
            )

        head = self.architecture.head
        if head.pooling == "gap":
            self._head_pool: tf.keras.layers.Layer = tf.keras.layers.GlobalAveragePooling2D(
                name="global_avg_pool"
            )
        elif head.pooling == "gmp":
            self._head_pool = tf.keras.layers.GlobalMaxPooling2D(name="global_max_pool")
        else:
            self._head_pool = tf.keras.layers.Flatten(name="head_flatten")

        head_l2 = float(head.l2 if head.l2 is not None else eff_l2)
        head_reg = _make_regularizer(head_l2)
        head_act_spec = (
            head.activation if head.activation is not None else head_act_override
        )

        self._head_layers: list[tuple[tf.keras.layers.Layer | None, ...]] = []
        for idx, units in enumerate(head.hidden_units):
            drop = (
                tf.keras.layers.Dropout(eff_head_dropout, name=f"head_dropout_{idx}")
                if eff_head_dropout > 0.0
                else None
            )
            fc = tf.keras.layers.Dense(
                units,
                activation=None,
                use_bias=(head.norm == "none"),
                kernel_regularizer=head_reg,
                name=f"head_fc_{idx}",
            )
            norm = _make_norm(head.norm, name=f"head_norm_{idx}")
            act = self._build_activation_layer(
                head_act_spec, name=f"head_act_{idx}", spatial=False
            )
            self._head_layers.append((drop, fc, norm, act, layer_accepts_training(act)))

        self._pre_logit_dropout = (
            tf.keras.layers.Dropout(eff_head_dropout, name="head_dropout_out")
            if not head.hidden_units and eff_head_dropout > 0.0
            else None
        )
        self._classifier = tf.keras.layers.Dense(
            self.num_classes,
            activation=None,
            kernel_regularizer=head_reg,
            name="logits",
        )

    @staticmethod
    def _describe_activation(
        activation: str | Callable[..., tf.Tensor] | tf.keras.layers.Layer | None,
    ) -> str:
        if activation is None:
            return "linear"
        if isinstance(activation, str):
            return activation.strip()
        if isinstance(activation, tf.keras.layers.Layer):
            return type(activation).__name__
        return getattr(activation, "__name__", type(activation).__name__)

    @staticmethod
    def _build_activation_layer(
        activation: str | Callable[..., tf.Tensor] | tf.keras.layers.Layer | None,
        *,
        name: str,
        spatial: bool,
    ) -> tf.keras.layers.Layer:
        if activation is None:
            return tf.keras.layers.Activation("linear", name=name)

        if isinstance(activation, str):
            raw = activation.strip()
            key = raw.lower().replace("-", "_")
            key = resolve_alias(key)
            registered = build_registered_activation(key, name)
            if registered is not None:
                return registered

            if key == "relu":
                return tf.keras.layers.ReLU(name=name)
            if key == "relu6":
                return tf.keras.layers.ReLU(max_value=6.0, name=name)
            if key in {"leaky_relu", "lrelu"}:
                return _make_leaky_relu(0.1, name=name)
            if key.startswith("leaky_relu_"):
                slope = float(key[len("leaky_relu_") :])
                return _make_leaky_relu(slope, name=name)
            if key == "prelu":
                if spatial:
                    return tf.keras.layers.PReLU(shared_axes=[1, 2], name=name)
                return tf.keras.layers.PReLU(name=name)
            if key == "elu":
                return tf.keras.layers.ELU(alpha=1.0, name=name)
            if key.startswith("elu_"):
                alpha = float(key[len("elu_") :])
                return tf.keras.layers.ELU(alpha=alpha, name=name)
            if key == "celu":
                return tf.keras.layers.Activation(_celu_fn, name=name)
            if key == "mish":
                return tf.keras.layers.Activation(_mish_fn, name=name)
            if key in {"csinelu", "c_sinelu"}:
                return CSineLU(p_init=0.0, w_init=1.0, name=name)
            if key in {"trainable_swish", "parametric_swish"}:
                return ParametricSwish(beta_init=1.0, trainable_beta=True, name=name)
            if key.startswith("swish_beta_"):
                beta = float(key[len("swish_beta_") :])
                return ParametricSwish(beta_init=beta, trainable_beta=False, name=name)
            if key == "silu":
                return tf.keras.layers.Activation("swish", name=name)

            return tf.keras.layers.Activation(raw, name=name)

        if isinstance(activation, type) and issubclass(activation, tf.keras.layers.Layer):
            return activation(name=name)

        if isinstance(activation, tf.keras.layers.Layer):
            cfg = activation.get_config()
            cfg["name"] = name
            return type(activation).from_config(cfg)

        if callable(activation):
            try:
                sig = inspect.signature(activation)
            except (TypeError, ValueError):
                return tf.keras.layers.Activation(activation, name=name)

            has_var_positional = any(
                p.kind is inspect.Parameter.VAR_POSITIONAL
                for p in sig.parameters.values()
            )
            required = [
                p
                for p in sig.parameters.values()
                if p.default is inspect.Parameter.empty
                and p.kind
                in (
                    inspect.Parameter.POSITIONAL_ONLY,
                    inspect.Parameter.POSITIONAL_OR_KEYWORD,
                    inspect.Parameter.KEYWORD_ONLY,
                )
            ]
            if not required and not has_var_positional:
                created = activation()
                if isinstance(created, tf.keras.layers.Layer):
                    cfg = created.get_config()
                    cfg["name"] = name
                    return type(created).from_config(cfg)
            return tf.keras.layers.Activation(activation, name=name)

        raise TypeError(f"Unsupported activation specification: {activation!r}")

    def call(self, inputs: tf.Tensor, training: bool = False) -> tf.Tensor:
        x = tf.cast(inputs, tf.float32)
        for stage in self._stages:
            x = stage(x, training=training)

        x = self._head_pool(x)
        for drop, fc, norm, act, needs_training in self._head_layers:
            if drop is not None:
                x = drop(x, training=training)
            x = fc(x)
            if norm is not None:
                x = norm(x, training=training)
            x = act(x, training=training) if needs_training else act(x)

        if self._pre_logit_dropout is not None:
            x = self._pre_logit_dropout(x, training=training)
        return self._classifier(x)