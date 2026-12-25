from __future__ import annotations

import math
from typing import Any

import tensorflow as tf


MODERN_ARCHITECTURE_NAMES: tuple[str, ...] = (
    "resstem4_mhsa3_seqpool",
    "convnext_v2_atto",
    "starnet_s1",
)


def _linspace(start: float, stop: float, num: int) -> list[float]:
    if num <= 0:
        return []
    if num == 1:
        return [float(start)]
    step = (stop - start) / (num - 1)
    return [float(start + i * step) for i in range(num)]


class DropPath(tf.keras.layers.Layer):
    """Stochastic depth per sample (works for both 3D token and 4D image tensors)."""

    def __init__(self, drop_prob: float = 0.0, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.drop_prob = float(drop_prob)

    def call(self, inputs: tf.Tensor, training: bool = False) -> tf.Tensor:
        if (not training) or self.drop_prob <= 0.0:
            return inputs
        keep_prob = 1.0 - self.drop_prob
        batch_size = tf.shape(inputs)[0]
        rank = inputs.shape.rank
        if rank is not None:
            noise_shape = (batch_size,) + (1,) * (rank - 1)
        else:
            noise_shape = tf.concat(
                [[batch_size], tf.ones([tf.rank(inputs) - 1], dtype=tf.int32)],
                axis=0,
            )
        random_tensor = keep_prob + tf.random.uniform(noise_shape, dtype=inputs.dtype)
        binary_mask = tf.floor(random_tensor)
        return (inputs / keep_prob) * binary_mask

    def get_config(self) -> dict[str, Any]:
        cfg = super().get_config()
        cfg["drop_prob"] = self.drop_prob
        return cfg


# ==============================================================================
# 1. ResStem-4 + 3xMHSA + SeqPool (Hybrid Residual Stem + Transformer)
# ==============================================================================


class ResStemBlock(tf.keras.layers.Layer):
    def __init__(self, filters: int, name: str | None = None, **kwargs: Any) -> None:
        super().__init__(name=name, **kwargs)
        self.filters = int(filters)
        prefix = name or "res_stem"

        self.conv1 = tf.keras.layers.Conv2D(
            self.filters,
            kernel_size=3,
            strides=2,
            padding="same",
            use_bias=False,
            name=f"{prefix}_conv1",
        )
        self.bn1 = tf.keras.layers.BatchNormalization(name=f"{prefix}_bn1")
        self.act1 = tf.keras.layers.Activation("gelu", name=f"{prefix}_gelu1")
        self.conv2 = tf.keras.layers.Conv2D(
            self.filters,
            kernel_size=3,
            strides=1,
            padding="same",
            use_bias=False,
            name=f"{prefix}_conv2",
        )
        self.bn2 = tf.keras.layers.BatchNormalization(name=f"{prefix}_bn2")

        self.skip_conv = tf.keras.layers.Conv2D(
            self.filters,
            kernel_size=1,
            strides=2,
            padding="valid",
            use_bias=False,
            name=f"{prefix}_skip_conv",
        )
        self.skip_bn = tf.keras.layers.BatchNormalization(name=f"{prefix}_skip_bn")
        self.out_act = tf.keras.layers.Activation("gelu", name=f"{prefix}_gelu_out")

    def call(self, inputs: tf.Tensor, training: bool = False) -> tf.Tensor:
        x = self.conv1(inputs)
        x = self.bn1(x, training=training)
        x = self.act1(x)
        x = self.conv2(x)
        x = self.bn2(x, training=training)

        skip = self.skip_conv(inputs)
        skip = self.skip_bn(skip, training=training)
        return self.out_act(x + skip)

    def get_config(self) -> dict[str, Any]:
        cfg = super().get_config()
        cfg["filters"] = self.filters
        return cfg


class DeterministicMathMHSA(tf.keras.layers.Layer):
    """Explicit scaled dot-product attention (no FlashAttention / fused kernel drift)."""

    def __init__(
        self,
        embed_dim: int,
        num_heads: int,
        attn_drop: float = 0.0,
        proj_drop: float = 0.0,
        name: str | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(name=name, **kwargs)
        if embed_dim % num_heads != 0:
            raise ValueError(
                f"embed_dim ({embed_dim}) must be divisible by num_heads ({num_heads})."
            )
        self.embed_dim = int(embed_dim)
        self.num_heads = int(num_heads)
        self.head_dim = self.embed_dim // self.num_heads
        self.scale = self.head_dim ** -0.5
        self.attn_drop_rate = float(attn_drop)
        self.proj_drop_rate = float(proj_drop)

        prefix = name or "mhsa"
        self.q_proj = tf.keras.layers.Dense(self.embed_dim, use_bias=True, name=f"{prefix}_q")
        self.k_proj = tf.keras.layers.Dense(self.embed_dim, use_bias=True, name=f"{prefix}_k")
        self.v_proj = tf.keras.layers.Dense(self.embed_dim, use_bias=True, name=f"{prefix}_v")
        self.out_proj = tf.keras.layers.Dense(
            self.embed_dim, use_bias=True, name=f"{prefix}_out"
        )
        self.attn_drop = tf.keras.layers.Dropout(self.attn_drop_rate, name=f"{prefix}_attn_drop")
        self.proj_drop = tf.keras.layers.Dropout(self.proj_drop_rate, name=f"{prefix}_proj_drop")

    def _split_heads(self, x: tf.Tensor, batch_size: tf.Tensor) -> tf.Tensor:
        seq_len = tf.shape(x)[1]
        x = tf.reshape(x, (batch_size, seq_len, self.num_heads, self.head_dim))
        return tf.transpose(x, perm=(0, 2, 1, 3))

    def call(self, inputs: tf.Tensor, training: bool = False) -> tf.Tensor:
        batch_size = tf.shape(inputs)[0]
        seq_len = tf.shape(inputs)[1]

        q = self._split_heads(self.q_proj(inputs), batch_size)
        k = self._split_heads(self.k_proj(inputs), batch_size)
        v = self._split_heads(self.v_proj(inputs), batch_size)

        # Deterministic math SDPA: float32 accumulation for numerical stability
        scores = tf.matmul(q, k, transpose_b=True) * tf.cast(self.scale, q.dtype)
        attn = tf.nn.softmax(scores, axis=-1)
        attn = self.attn_drop(attn, training=training)

        out = tf.matmul(attn, v)
        out = tf.transpose(out, perm=(0, 2, 1, 3))
        out = tf.reshape(out, (batch_size, seq_len, self.embed_dim))
        out = self.out_proj(out)
        return self.proj_drop(out, training=training)

    def get_config(self) -> dict[str, Any]:
        cfg = super().get_config()
        cfg.update(
            {
                "embed_dim": self.embed_dim,
                "num_heads": self.num_heads,
                "attn_drop": self.attn_drop_rate,
                "proj_drop": self.proj_drop_rate,
            }
        )
        return cfg


class TransformerEncoderBlock(tf.keras.layers.Layer):
    def __init__(
        self,
        embed_dim: int = 192,
        num_heads: int = 4,
        mlp_dim: int = 384,
        dropout_rate: float = 0.0,
        drop_path: float = 0.0,
        name: str | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(name=name, **kwargs)
        self.embed_dim = int(embed_dim)
        self.num_heads = int(num_heads)
        self.mlp_dim = int(mlp_dim)
        self.dropout_rate = float(dropout_rate)
        self.drop_path_rate = float(drop_path)

        prefix = name or "tx_block"
        self.norm1 = tf.keras.layers.LayerNormalization(epsilon=1e-6, name=f"{prefix}_ln1")
        self.attn = DeterministicMathMHSA(
            embed_dim=self.embed_dim,
            num_heads=self.num_heads,
            attn_drop=self.dropout_rate,
            proj_drop=self.dropout_rate,
            name=f"{prefix}_mhsa",
        )
        self.dp1 = DropPath(self.drop_path_rate, name=f"{prefix}_dp1")

        self.norm2 = tf.keras.layers.LayerNormalization(epsilon=1e-6, name=f"{prefix}_ln2")
        self.fc1 = tf.keras.layers.Dense(self.mlp_dim, use_bias=True, name=f"{prefix}_mlp_fc1")
        self.act = tf.keras.layers.Activation("gelu", name=f"{prefix}_mlp_gelu")
        self.drop1 = tf.keras.layers.Dropout(self.dropout_rate, name=f"{prefix}_mlp_drop1")
        self.fc2 = tf.keras.layers.Dense(self.embed_dim, use_bias=True, name=f"{prefix}_mlp_fc2")
        self.drop2 = tf.keras.layers.Dropout(self.dropout_rate, name=f"{prefix}_mlp_drop2")
        self.dp2 = DropPath(self.drop_path_rate, name=f"{prefix}_dp2")

    def call(self, inputs: tf.Tensor, training: bool = False) -> tf.Tensor:
        x = inputs + self.dp1(self.attn(self.norm1(inputs), training=training), training=training)
        h = self.norm2(x)
        h = self.fc1(h)
        h = self.act(h)
        h = self.drop1(h, training=training)
        h = self.fc2(h)
        h = self.drop2(h, training=training)
        return x + self.dp2(h, training=training)

    def get_config(self) -> dict[str, Any]:
        cfg = super().get_config()
        cfg.update(
            {
                "embed_dim": self.embed_dim,
                "num_heads": self.num_heads,
                "mlp_dim": self.mlp_dim,
                "dropout_rate": self.dropout_rate,
                "drop_path": self.drop_path_rate,
            }
        )
        return cfg


class ResStem4MHSA3SeqPool(tf.keras.Model):
    def __init__(
        self,
        num_classes: int = 4,
        stem_dims: tuple[int, ...] = (32, 64, 128, 192),
        num_tx_blocks: int = 3,
        num_heads: int = 4,
        mlp_dim: int = 384,
        dropout_rate: float = 0.0,
        drop_path_rate: float = 0.1,
        name: str = "resstem4_mhsa3_seqpool",
        **kwargs: Any,
    ) -> None:
        super().__init__(name=name, **kwargs)
        self.num_classes = int(num_classes)
        self.stem_dims = tuple(int(d) for d in stem_dims)
        self.embed_dim = self.stem_dims[-1]
        self.num_tx_blocks = int(num_tx_blocks)
        self.num_heads = int(num_heads)
        self.mlp_dim = int(mlp_dim)
        self.dropout_rate = float(dropout_rate)
        self.drop_path_rate = float(drop_path_rate)

        self.stem_blocks = [
            ResStemBlock(dim, name=f"stem_b{i}") for i, dim in enumerate(self.stem_dims)
        ]

        dp_rates = _linspace(0.0, self.drop_path_rate, self.num_tx_blocks)
        self.tx_blocks = [
            TransformerEncoderBlock(
                embed_dim=self.embed_dim,
                num_heads=self.num_heads,
                mlp_dim=self.mlp_dim,
                dropout_rate=self.dropout_rate,
                drop_path=dp_rates[i],
                name=f"tx_b{i}",
            )
            for i in range(self.num_tx_blocks)
        ]

        self.seq_pool_attn = tf.keras.layers.Dense(1, use_bias=True, name="seqpool_attn")
        self.head_norm = tf.keras.layers.LayerNormalization(epsilon=1e-6, name="head_norm")
        self.head_drop = tf.keras.layers.Dropout(self.dropout_rate, name="head_drop")
        self.classifier = tf.keras.layers.Dense(
            self.num_classes, use_bias=True, name="classifier"
        )
        self.pos_embed: tf.Variable | None = None

    def build(self, input_shape: tf.TensorShape) -> None:
        h = input_shape[1]
        w = input_shape[2]
        if h is None or w is None:
            raise ValueError(
                "ResStem4MHSA3SeqPool requires static spatial dimensions (H, W) at build time."
            )
        for _ in self.stem_dims:
            h = math.ceil(int(h) / 2)
            w = math.ceil(int(w) / 2)
        num_tokens = h * w
        self.pos_embed = self.add_weight(
            name="pos_embed",
            shape=(1, num_tokens, self.embed_dim),
            initializer=tf.keras.initializers.TruncatedNormal(stddev=0.02),
            trainable=True,
        )
        super().build(input_shape)

    def call(self, inputs: tf.Tensor, training: bool = False) -> tf.Tensor:
        x = inputs
        for blk in self.stem_blocks:
            x = blk(x, training=training)

        batch_size = tf.shape(x)[0]
        tokens = tf.reshape(x, (batch_size, -1, self.embed_dim))
        if self.pos_embed is not None:
            tokens = tokens + tf.cast(self.pos_embed, tokens.dtype)

        for blk in self.tx_blocks:
            tokens = blk(tokens, training=training)

        attn_weights = tf.nn.softmax(self.seq_pool_attn(tokens), axis=1)
        pooled = tf.reduce_sum(attn_weights * tokens, axis=1)
        pooled = self.head_norm(pooled)
        pooled = self.head_drop(pooled, training=training)
        return self.classifier(pooled)


# ==============================================================================
# 2. ConvNeXt V2-Atto (Pure CNN + Global Response Normalization)
# ==============================================================================


class GlobalResponseNormalization(tf.keras.layers.Layer):
    """GRN layer from Woo et al. (CVPR 2023): gamma * (x * nx) + beta + x."""

    def __init__(self, epsilon: float = 1e-6, name: str | None = None, **kwargs: Any) -> None:
        super().__init__(name=name, **kwargs)
        self.epsilon = float(epsilon)
        self.gamma: tf.Variable | None = None
        self.beta: tf.Variable | None = None

    def build(self, input_shape: tf.TensorShape) -> None:
        channels = int(input_shape[-1])
        self.gamma = self.add_weight(
            name="gamma",
            shape=(1, 1, 1, channels),
            initializer="zeros",
            trainable=True,
        )
        self.beta = self.add_weight(
            name="beta",
            shape=(1, 1, 1, channels),
            initializer="zeros",
            trainable=True,
        )
        super().build(input_shape)

    def call(self, inputs: tf.Tensor) -> tf.Tensor:
        gx = tf.sqrt(
            tf.reduce_sum(tf.square(inputs), axis=(1, 2), keepdims=True)
            + (self.epsilon * self.epsilon)
        )
        nx = gx / (tf.reduce_mean(gx, axis=-1, keepdims=True) + self.epsilon)
        gamma = tf.cast(self.gamma, inputs.dtype)
        beta = tf.cast(self.beta, inputs.dtype)
        return gamma * (inputs * nx) + beta + inputs

    def get_config(self) -> dict[str, Any]:
        cfg = super().get_config()
        cfg["epsilon"] = self.epsilon
        return cfg


class ConvNeXtV2Block(tf.keras.layers.Layer):
    def __init__(
        self,
        dim: int,
        expansion: int = 4,
        drop_path: float = 0.0,
        name: str | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(name=name, **kwargs)
        self.dim = int(dim)
        self.expansion = int(expansion)
        self.drop_path_rate = float(drop_path)

        prefix = name or "cnx2_block"
        self.dwconv = tf.keras.layers.DepthwiseConv2D(
            kernel_size=7,
            strides=1,
            padding="same",
            use_bias=True,
            name=f"{prefix}_dwconv",
        )
        self.norm = tf.keras.layers.LayerNormalization(epsilon=1e-6, name=f"{prefix}_ln")
        self.pwconv1 = tf.keras.layers.Dense(
            self.expansion * self.dim, use_bias=True, name=f"{prefix}_pwconv1"
        )
        self.act = tf.keras.layers.Activation("gelu", name=f"{prefix}_gelu")
        self.grn = GlobalResponseNormalization(epsilon=1e-6, name=f"{prefix}_grn")
        self.pwconv2 = tf.keras.layers.Dense(
            self.dim, use_bias=True, name=f"{prefix}_pwconv2"
        )
        self.dp = DropPath(self.drop_path_rate, name=f"{prefix}_dp")

    def call(self, inputs: tf.Tensor, training: bool = False) -> tf.Tensor:
        x = self.dwconv(inputs)
        x = self.norm(x)
        x = self.pwconv1(x)
        x = self.act(x)
        x = self.grn(x)
        x = self.pwconv2(x)
        return inputs + self.dp(x, training=training)

    def get_config(self) -> dict[str, Any]:
        cfg = super().get_config()
        cfg.update(
            {
                "dim": self.dim,
                "expansion": self.expansion,
                "drop_path": self.drop_path_rate,
            }
        )
        return cfg


class ConvNeXtV2Atto(tf.keras.Model):
    def __init__(
        self,
        num_classes: int = 4,
        depths: tuple[int, ...] = (2, 2, 6, 2),
        dims: tuple[int, ...] = (40, 80, 160, 320),
        dropout_rate: float = 0.0,
        drop_path_rate: float = 0.1,
        name: str = "convnext_v2_atto",
        **kwargs: Any,
    ) -> None:
        super().__init__(name=name, **kwargs)
        self.num_classes = int(num_classes)
        self.depths = tuple(int(d) for d in depths)
        self.dims = tuple(int(d) for d in dims)
        self.dropout_rate = float(dropout_rate)
        self.drop_path_rate = float(drop_path_rate)

        self.downsample_layers: list[tf.keras.layers.Layer] = []
        stem = tf.keras.Sequential(
            [
                tf.keras.layers.Conv2D(
                    self.dims[0],
                    kernel_size=4,
                    strides=4,
                    padding="valid",
                    use_bias=True,
                    name="stem_conv",
                ),
                tf.keras.layers.LayerNormalization(epsilon=1e-6, name="stem_ln"),
            ],
            name="stem",
        )
        self.downsample_layers.append(stem)

        for i in range(len(self.dims) - 1):
            ds = tf.keras.Sequential(
                [
                    tf.keras.layers.LayerNormalization(epsilon=1e-6, name=f"ds{i+1}_ln"),
                    tf.keras.layers.Conv2D(
                        self.dims[i + 1],
                        kernel_size=2,
                        strides=2,
                        padding="valid",
                        use_bias=True,
                        name=f"ds{i+1}_conv",
                    ),
                ],
                name=f"downsample_{i+1}",
            )
            self.downsample_layers.append(ds)

        dp_rates = _linspace(0.0, self.drop_path_rate, sum(self.depths))
        self.stages: list[list[ConvNeXtV2Block]] = []
        cursor = 0
        for stage_idx, (dim, depth) in enumerate(zip(self.dims, self.depths)):
            blocks = [
                ConvNeXtV2Block(
                    dim=dim,
                    expansion=4,
                    drop_path=dp_rates[cursor + b_idx],
                    name=f"s{stage_idx}_b{b_idx}",
                )
                for b_idx in range(depth)
            ]
            cursor += depth
            self.stages.append(blocks)

        self.gap = tf.keras.layers.GlobalAveragePooling2D(name="gap")
        self.head_norm = tf.keras.layers.LayerNormalization(epsilon=1e-6, name="head_ln")
        self.head_drop = tf.keras.layers.Dropout(self.dropout_rate, name="head_drop")
        self.classifier = tf.keras.layers.Dense(
            self.num_classes, use_bias=True, name="classifier"
        )

    def call(self, inputs: tf.Tensor, training: bool = False) -> tf.Tensor:
        x = inputs
        for ds, blocks in zip(self.downsample_layers, self.stages):
            x = ds(x)
            for blk in blocks:
                x = blk(x, training=training)
        x = self.gap(x)
        x = self.head_norm(x)
        x = self.head_drop(x, training=training)
        return self.classifier(x)


# ==============================================================================
# 3. StarNet-S1 (Minimalist Multiplicative-Gate CNN, Ma et al., CVPR 2024)
# ==============================================================================


class ConvBN(tf.keras.layers.Layer):
    def __init__(
        self,
        out_channels: int,
        kernel_size: int = 1,
        strides: int = 1,
        padding: str = "same",
        with_bn: bool = True,
        name: str | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(name=name, **kwargs)
        self.out_channels = int(out_channels)
        self.kernel_size = int(kernel_size)
        self.strides = int(strides)
        self.padding = padding
        self.with_bn = bool(with_bn)

        prefix = name or "convbn"
        self.conv = tf.keras.layers.Conv2D(
            self.out_channels,
            kernel_size=self.kernel_size,
            strides=self.strides,
            padding=self.padding,
            use_bias=not self.with_bn,
            name=f"{prefix}_conv",
        )
        self.bn = (
            tf.keras.layers.BatchNormalization(
                momentum=0.9, epsilon=1e-5, name=f"{prefix}_bn"
            )
            if self.with_bn
            else None
        )

    def call(self, inputs: tf.Tensor, training: bool = False) -> tf.Tensor:
        x = self.conv(inputs)
        if self.bn is not None:
            x = self.bn(x, training=training)
        return x

    def get_config(self) -> dict[str, Any]:
        cfg = super().get_config()
        cfg.update(
            {
                "out_channels": self.out_channels,
                "kernel_size": self.kernel_size,
                "strides": self.strides,
                "padding": self.padding,
                "with_bn": self.with_bn,
            }
        )
        return cfg


class StarBlock(tf.keras.layers.Layer):
    def __init__(
        self,
        dim: int,
        mlp_ratio: int = 4,
        drop_path: float = 0.0,
        name: str | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(name=name, **kwargs)
        self.dim = int(dim)
        self.mlp_ratio = int(mlp_ratio)
        self.drop_path_rate = float(drop_path)
        hidden = self.mlp_ratio * self.dim

        prefix = name or "star_block"
        self.dwconv = tf.keras.layers.DepthwiseConv2D(
            kernel_size=7,
            strides=1,
            padding="same",
            use_bias=False,
            name=f"{prefix}_dwconv1",
        )
        self.dwbn = tf.keras.layers.BatchNormalization(
            momentum=0.9, epsilon=1e-5, name=f"{prefix}_dwbn1"
        )
        self.f1 = ConvBN(hidden, kernel_size=1, with_bn=False, name=f"{prefix}_f1")
        self.f2 = ConvBN(hidden, kernel_size=1, with_bn=False, name=f"{prefix}_f2")
        self.g = ConvBN(self.dim, kernel_size=1, with_bn=True, name=f"{prefix}_g")
        self.dwconv2 = tf.keras.layers.DepthwiseConv2D(
            kernel_size=7,
            strides=1,
            padding="same",
            use_bias=False,
            name=f"{prefix}_dwconv2",
        )
        self.dwbn2 = tf.keras.layers.BatchNormalization(
            momentum=0.9, epsilon=1e-5, name=f"{prefix}_dwbn2"
        )
        self.dp = DropPath(self.drop_path_rate, name=f"{prefix}_dp")

    def call(self, inputs: tf.Tensor, training: bool = False) -> tf.Tensor:
        x = self.dwconv(inputs)
        x = self.dwbn(x, training=training)
        x1 = self.f1(x, training=training)
        x2 = self.f2(x, training=training)
        x = tf.nn.relu6(x1) * x2
        x = self.g(x, training=training)
        x = self.dwconv2(x)
        x = self.dwbn2(x, training=training)
        return inputs + self.dp(x, training=training)

    def get_config(self) -> dict[str, Any]:
        cfg = super().get_config()
        cfg.update(
            {
                "dim": self.dim,
                "mlp_ratio": self.mlp_ratio,
                "drop_path": self.drop_path_rate,
            }
        )
        return cfg


class StarNetS1(tf.keras.Model):
    def __init__(
        self,
        num_classes: int = 4,
        base_dim: int = 24,
        depths: tuple[int, ...] = (2, 2, 8, 3),
        mlp_ratio: int = 4,
        dropout_rate: float = 0.0,
        drop_path_rate: float = 0.1,
        name: str = "starnet_s1",
        **kwargs: Any,
    ) -> None:
        super().__init__(name=name, **kwargs)
        self.num_classes = int(num_classes)
        self.base_dim = int(base_dim)
        self.depths = tuple(int(d) for d in depths)
        self.mlp_ratio = int(mlp_ratio)
        self.dropout_rate = float(dropout_rate)
        self.drop_path_rate = float(drop_path_rate)

        self.stem_convbn = ConvBN(32, kernel_size=3, strides=2, with_bn=True, name="stem")
        dp_rates = _linspace(0.0, self.drop_path_rate, sum(self.depths))

        self.stage_downsamples: list[ConvBN] = []
        self.stage_blocks: list[list[StarBlock]] = []
        cursor = 0
        for i_layer, depth in enumerate(self.depths):
            embed_dim = self.base_dim * (2 ** i_layer)
            self.stage_downsamples.append(
                ConvBN(
                    embed_dim,
                    kernel_size=3,
                    strides=2,
                    with_bn=True,
                    name=f"s{i_layer}_ds",
                )
            )
            blocks = [
                StarBlock(
                    dim=embed_dim,
                    mlp_ratio=self.mlp_ratio,
                    drop_path=dp_rates[cursor + b_idx],
                    name=f"s{i_layer}_b{b_idx}",
                )
                for b_idx in range(depth)
            ]
            cursor += depth
            self.stage_blocks.append(blocks)

        self.head_norm = tf.keras.layers.BatchNormalization(
            momentum=0.9, epsilon=1e-5, name="head_bn"
        )
        self.gap = tf.keras.layers.GlobalAveragePooling2D(name="gap")
        self.head_drop = tf.keras.layers.Dropout(self.dropout_rate, name="head_drop")
        self.classifier = tf.keras.layers.Dense(
            self.num_classes, use_bias=True, name="classifier"
        )

    def call(self, inputs: tf.Tensor, training: bool = False) -> tf.Tensor:
        x = tf.nn.relu6(self.stem_convbn(inputs, training=training))
        for ds, blocks in zip(self.stage_downsamples, self.stage_blocks):
            x = ds(x, training=training)
            for blk in blocks:
                x = blk(x, training=training)
        x = self.head_norm(x, training=training)
        x = self.gap(x)
        x = self.head_drop(x, training=training)
        return self.classifier(x)


# ==============================================================================
# Factory & Analytical MAC/Shape Estimators
# ==============================================================================


def build_modern_architecture(
    arch_name: str,
    *,
    num_classes: int = 4,
    dropout_rate: float = 0.0,
    drop_path_rate: float = 0.1,
) -> tf.keras.Model:
    key = str(arch_name).strip().lower().replace("-", "_").replace(" ", "_")
    if key == "resstem4_mhsa3_seqpool":
        return ResStem4MHSA3SeqPool(
            num_classes=num_classes,
            stem_dims=(32, 64, 128, 192),
            num_tx_blocks=3,
            num_heads=4,
            mlp_dim=384,
            dropout_rate=dropout_rate,
            drop_path_rate=drop_path_rate,
        )
    if key == "convnext_v2_atto":
        return ConvNeXtV2Atto(
            num_classes=num_classes,
            depths=(2, 2, 6, 2),
            dims=(40, 80, 160, 320),
            dropout_rate=dropout_rate,
            drop_path_rate=drop_path_rate,
        )
    if key == "starnet_s1":
        return StarNetS1(
            num_classes=num_classes,
            base_dim=24,
            depths=(2, 2, 8, 3),
            mlp_ratio=4,
            dropout_rate=dropout_rate,
            drop_path_rate=drop_path_rate,
        )
    raise ValueError(
        f"Unknown modern architecture '{arch_name}'. Available: {list(MODERN_ARCHITECTURE_NAMES)}"
    )


def estimate_modern_arch_stats(
    arch_name: str,
    input_size: int,
    in_channels: int,
    num_classes: int,
) -> tuple[int, int, str, float]:
    """Returns (num_stages, num_conv_layers, final_spatial_size, estimated_macs_m)."""
    key = str(arch_name).strip().lower().replace("-", "_").replace(" ", "_")
    h = w = int(input_size)
    c = int(in_channels)
    macs = 0

    if key == "resstem4_mhsa3_seqpool":
        stem_dims = (32, 64, 128, 192)
        for out_c in stem_dims:
            h = math.ceil(h / 2)
            w = math.ceil(w / 2)
            macs += h * w * c * out_c * 9       # conv1 3x3 s=2
            macs += h * w * out_c * out_c * 9   # conv2 3x3 s=1
            macs += h * w * c * out_c           # skip  1x1 s=2
            c = out_c

        n_tokens = h * w
        d = stem_dims[-1]
        num_heads = 4
        head_dim = d // num_heads
        mlp_dim = 384
        for _ in range(3):
            macs += n_tokens * 4 * d * d                    # Q, K, V, Out projections
            macs += 2 * num_heads * n_tokens * n_tokens * head_dim  # QK^T + Attn*V
            macs += n_tokens * 2 * d * mlp_dim              # MLP fc1 + fc2
        macs += n_tokens * d + n_tokens * d + d * num_classes  # SeqPool + head
        return 7, len(stem_dims) * 3, f"{n_tokens}x{d}", round(macs / 1e6, 3)

    if key == "convnext_v2_atto":
        dims = (40, 80, 160, 320)
        depths = (2, 2, 6, 2)
        h //= 4
        w //= 4
        macs += h * w * c * dims[0] * 16
        c = dims[0]
        num_convs = 1

        for stage_idx, (dim, depth) in enumerate(zip(dims, depths)):
            if stage_idx > 0:
                h //= 2
                w //= 2
                macs += h * w * c * dim * 4
                c = dim
                num_convs += 1
            for _ in range(depth):
                macs += h * w * (dim * 49 + 8 * dim * dim)
                num_convs += 3  # dwconv + 2 pointwise
        macs += c * num_classes
        return len(dims), num_convs, f"{h}x{w}", round(macs / 1e6, 3)

    if key == "starnet_s1":
        base_dim = 24
        depths = (2, 2, 8, 3)
        mlp_ratio = 4
        h = math.ceil(h / 2)
        w = math.ceil(w / 2)
        macs += h * w * c * 32 * 9
        c = 32
        num_convs = 1

        for stage_idx, depth in enumerate(depths):
            dim = base_dim * (2 ** stage_idx)
            h = math.ceil(h / 2)
            w = math.ceil(w / 2)
            macs += h * w * c * dim * 9
            c = dim
            num_convs += 1
            for _ in range(depth):
                macs += h * w * (2 * dim * 49 + 3 * mlp_ratio * dim * dim)
                num_convs += 5  # 2 dwconv + f1 + f2 + g
        macs += c * num_classes
        return len(depths), num_convs, f"{h}x{w}", round(macs / 1e6, 3)

    raise ValueError(f"Unknown modern architecture '{arch_name}'.")