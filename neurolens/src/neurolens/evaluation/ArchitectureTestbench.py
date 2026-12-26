from __future__ import annotations

import argparse
import csv
from datetime import datetime
import gc
import hashlib
import json
import math
import os
import random
import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Dict, List, Sequence

import numpy as np
import tensorflow as tf

try:
    from scipy import stats
except ImportError:
    stats = None

from neurolens.data_management.TumorClass import TumorClass
from neurolens.data_storage.ModelConfig import ModelConfig
from neurolens.evaluation.Testbench import (
    ExperimentSpec,
    Testbench,
    _format_duration,
)
from neurolens.network.BlockSpecs import ArchitectureSpec, ConvStageSpec, HeadSpec
from neurolens.network.CNNClassifier import ActivationSpecType, CNNClassifier
from neurolens.network.ModernArchitectures import (
    build_modern_architecture,
    estimate_modern_arch_stats,
)


_PARAM_FREE_ACTIVATIONS = {
    "relu",
    "relu6",
    "leaky_relu",
    "lrelu",
    "elu",
    "celu",
    "mish",
    "gelu",
    "swish",
    "silu",
    "tanh",
    "sigmoid",
    "linear",
}


def _fin(v: float, default: float = 1e9) -> float:
    v = float(v)
    return v if math.isfinite(v) else default


def _norm_key(value: object) -> str:
    return str(value or "").strip().lower().replace("-", "_").replace(" ", "_")


def _is_param_free_activation(name: str) -> bool:
    key = _norm_key(name)
    return (
        key in _PARAM_FREE_ACTIVATIONS
        or key.startswith("leaky_relu_")
        or key.startswith("elu_")
        or key.startswith("swish_beta_")
    )


def _format_topology(arch: ArchitectureSpec) -> str:
    parts = []
    for b in arch.blocks:
        p = "M" if b.pool == "max" else ("A" if b.pool == "avg" else "N")
        parts.append(f"{b.filters}x{b.num_convs}{p}")
    head_tag = arch.head.pooling
    if arch.head.hidden_units:
        head_tag += ":" + "x".join(str(u) for u in arch.head.hidden_units)
    return f"{'-'.join(parts)}|{head_tag}"


def _hash_payload(payload: dict) -> str:
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:12]


def _estimate_arch_stats(
    arch: ArchitectureSpec, input_size: int, num_classes: int
) -> tuple[int, int, str, float]:
    """Returns (num_stages, num_conv_layers, final_spatial_size, estimated_macs_m)."""
    h = w = int(input_size)
    c = int(arch.in_channels)
    num_convs = 0
    macs = 0

    for b in arch.blocks:
        for idx in range(b.num_convs):
            stride = b.strides if idx == 0 else 1
            if b.padding == "same":
                h = math.ceil(h / stride)
                w = math.ceil(w / stride)
            else:
                eff_k = b.dilation_rate * (b.kernel_size - 1) + 1
                h = (h - eff_k) // stride + 1
                w = (w - eff_k) // stride + 1
            if b.depthwise_separable:
                macs += h * w * (b.kernel_size * b.kernel_size * c + c * b.filters)
            else:
                macs += h * w * b.filters * (b.kernel_size * b.kernel_size * c)
            c = b.filters
            num_convs += 1

        if b.pool != "none":
            p_stride = b.pool_strides if b.pool_strides is not None else b.pool_size
            h = (h - b.pool_size) // p_stride + 1
            w = (w - b.pool_size) // p_stride + 1

    if h < 1 or w < 1:
        raise ValueError(
            f"Architecture collapses spatial dimensions to {h}x{w} for input_size={input_size}."
        )

    in_units = c if arch.head.pooling in ("gap", "gmp") else (h * w * c)
    for units in arch.head.hidden_units:
        macs += in_units * units
        in_units = units
    macs += in_units * num_classes

    return len(arch.blocks), num_convs, f"{h}x{w}", round(macs / 1e6, 3)


@dataclass(frozen=True)
class ArchPreset:
    name: str
    family: str
    ref_param_count: int
    kind: str = "cnn"  # "cnn" | "modern"
    stages: tuple[tuple[int, int, str], ...] = ()  # classic CNN only
    topology_label: str = ""  # modern architecture display label
    native_activation: str | None = None  # modern architecture intrinsic activation

    def build_spec(
        self,
        *,
        in_channels: int,
        conv_activation: str,
        head_activation: str,
        use_conv_bias: bool = True,
    ) -> ArchitectureSpec:
        if self.kind != "cnn":
            raise ValueError(f"Preset '{self.name}' is a modern architecture, not an ArchitectureSpec CNN.")
        blocks = tuple(
            ConvStageSpec(
                filters=filters,
                num_convs=num_convs,
                kernel_size=3,
                padding="same",
                norm="batch",
                use_bias=use_conv_bias,
                pool=pool,
                pool_size=2,
            )
            for filters, num_convs, pool in self.stages
        )
        head = HeadSpec(pooling="gap", hidden_units=(), norm="none")
        arch = ArchitectureSpec(
            blocks=blocks,
            head=head,
            in_channels=int(in_channels),
            default_conv_activation=conv_activation,
            default_head_activation=head_activation,
            default_l2=0.0,
        )
        arch.validate()
        return arch


ARCHITECTURE_PRESETS: tuple[ArchPreset, ...] = (
    # --- 7 classic CNN baselines ---
    ArchPreset(
        name="arhitectura_initiala",
        family="Baseline",
        stages=((16, 1, "max"), (32, 1, "max"), (64, 1, "none")),
        ref_param_count=24_004,
    ),
    ArchPreset(
        name="arhitectura_extinsa",
        family="Scaled",
        stages=((20, 1, "max"), (40, 1, "max"), (80, 1, "max"), (160, 1, "none")),
        ref_param_count=153_524,
    ),
    ArchPreset(
        name="deep_1",
        family="Deep",
        stages=((24, 2, "max"), (48, 2, "max"), (96, 2, "max"), (192, 2, "none")),
        ref_param_count=662_956,
    ),
    ArchPreset(
        name="deep_2",
        family="Deep",
        stages=((24, 3, "max"), (48, 3, "max"), (96, 3, "max"), (128, 3, "none")),
        ref_param_count=680_244,
    ),
    ArchPreset(
        name="wide_1",
        family="Wide",
        stages=((80, 1, "max"), (160, 1, "max"), (320, 1, "none")),
        ref_param_count=580_804,
    ),
    ArchPreset(
        name="wide_2",
        family="Wide",
        stages=((64, 1, "max"), (128, 1, "max"), (192, 1, "max"), (256, 1, "none")),
        ref_param_count=742_084,
    ),
    ArchPreset(
        name="arhitectura_proprie",
        family="Custom",
        stages=(
            (24, 2, "max"),
            (48, 3, "max"),
            (96, 1, "max"),
            (128, 1, "max"),
            (192, 1, "max"),
            (256, 1, "none"),
        ),
        ref_param_count=878_204,
    ),
    # --- 3 modern upgrades ---
    ArchPreset(
        name="resstem4_mhsa3_seqpool",
        family="HybridViT",
        kind="modern",
        ref_param_count=1_783_493,
        topology_label="ResStem(32-64-128-192)|3xMHSA(h4,d192,mlp384)|SeqPool",
        native_activation="gelu",
    ),
    ArchPreset(
        name="convnext_v2_atto",
        family="ModernCNN",
        kind="modern",
        ref_param_count=3_387_404,
        topology_label="Patch4x4|40x2-80x2-160x6-320x2(dw7,GRN)|GAP+LN",
        native_activation="gelu",
    ),
    ArchPreset(
        name="starnet_s1",
        family="StarCNN",
        kind="modern",
        ref_param_count=2_684_580,
        topology_label="Conv3x2(32)|24x2-48x2-96x8-192x3(dw7,StarReLU6)|BN+GAP",
        native_activation="relu6",
    ),
)


@dataclass(frozen=True)
class ArchExperimentSpec:
    stage: str
    name: str
    family: str
    kind: str  # "cnn" | "modern"
    architecture: ArchitectureSpec | None
    in_channels: int
    arch_hash: str
    arch_topology: str
    num_stages: int
    num_conv_layers: int
    final_spatial_size: str
    estimated_macs_m: float
    ref_param_count: int
    conv_activation: str
    head_activation: str
    dropout_rate: float
    drop_path_rate: float
    use_conv_bias: bool
    preprocess_sig: str
    seed: int = 42

    @property
    def activation_arg(self) -> ActivationSpecType:
        if self.conv_activation == self.head_activation:
            return self.conv_activation
        return (self.conv_activation, self.head_activation)

    @property
    def activation_label(self) -> str:
        if self.conv_activation == self.head_activation:
            return self.conv_activation
        return f"{self.conv_activation}+{self.head_activation}"

    def config_signature(self) -> str:
        return (
            f"arch={self.arch_hash}|"
            f"conv_act={self.conv_activation}|head_act={self.head_activation}|"
            f"drop={self.dropout_rate:.6g}|"
            f"{self.preprocess_sig}"
        )


class _ArchitectureRepository:
    def __init__(self, run_dir: Path) -> None:
        self.run_dir = Path(run_dir)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self._checkpoint = str(self.run_dir / "model.weights.h5")
        self._confPath = str(self.run_dir / "model.json")
        self._modernConfPath = self.run_dir / "modern_model.json"
        self._config: ModelConfig | None = None

    def getCheckpointPath(self) -> str:
        return self._checkpoint

    def saveConfig(self, config: ModelConfig) -> None:
        if not config.validate():
            raise ValueError("Invalid model configuration")
        self._config = config
        Path(self._confPath).write_text(
            json.dumps(config.to_dict(), indent=2), encoding="utf-8"
        )

    def saveModernConfig(self, payload: dict) -> None:
        self._modernConfPath.write_text(
            json.dumps(payload, indent=2), encoding="utf-8"
        )

    def loadConfig(self) -> ModelConfig:
        if self._config is not None:
            return self._config
        raw = json.loads(Path(self._confPath).read_text(encoding="utf-8"))
        self._config = ModelConfig.from_dict(raw)
        if not self._config.validate():
            raise ValueError("Invalid model configuration")
        return self._config

    def loadModel(
        self,
        *,
        spec: ArchExperimentSpec,
        config: ModelConfig | None = None,
        input_size: int = 128,
        num_classes: int = 4,
    ) -> tf.keras.Model:
        if spec.kind == "modern":
            if self._modernConfPath.exists():
                meta = json.loads(self._modernConfPath.read_text(encoding="utf-8"))
                arch_name = str(meta["arch_name"])
                in_ch = int(meta["in_channels"])
                h = int(meta["input_height"])
                w = int(meta["input_width"])
                n_cls = int(meta["num_classes"])
                drop_r = float(meta["dropout_rate"])
                dp_r = float(meta["drop_path_rate"])
            else:
                arch_name = spec.name
                in_ch = spec.in_channels
                h = w = int(input_size)
                n_cls = int(num_classes)
                drop_r = spec.dropout_rate
                dp_r = spec.drop_path_rate
            model = build_modern_architecture(
                arch_name,
                num_classes=n_cls,
                dropout_rate=drop_r,
                drop_path_rate=dp_r,
            )
            dummy = tf.zeros((1, h, w, in_ch), dtype=tf.float32)
            model(dummy, training=False)
            model.load_weights(self._checkpoint)
            return model

        cfg = config or self.loadConfig()
        arch = spec.architecture if spec.architecture is not None else cfg.resolved_architecture()
        model = CNNClassifier(
            cfg,
            architecture=arch,
            dropoutRate=spec.dropout_rate,
            activation=spec.activation_arg,
            l2=0.0,
        )
        dummy = tf.zeros(
            (1, cfg.inputHeight, cfg.inputWidth, arch.in_channels), dtype=tf.float32
        )
        model(dummy, training=False)
        model.load_weights(self._checkpoint)
        return model


class ArchitectureTestbench:

    BASELINE_NAME = "arhitectura_initiala"

    CSV_FIELDS = [
        "run_id",
        "stage",
        "experiment_name",
        "arch_family",
        "arch_hash",
        "arch_topology",
        "num_stages",
        "num_conv_layers",
        "final_spatial_size",
        "estimated_macs_m",
        "ref_param_count",
        "conv_activation",
        "head_activation",
        "activation_name",
        "dropout_rate",
        "use_conv_bias",
        "seed",
        "train_per_class",
        "val_total",
        "test_total",
        "crop_to_brain",
        "n4_bias",
        "input_size",
        "aug_copies",
        "aug_preset",
        "denoise_method",
        "edge_filter",
        "contrast_method",
        "intensity_norm",
        "feature_channels",
        "foreground_zscore",
        "pipeline_signature",
        "epochs_completed",
        "best_epoch",
        "train_time_s",
        "mean_epoch_ms",
        "inference_time_ms_per_img",
        "parameter_count",
        "final_train_loss",
        "best_val_loss",
        "best_val_macro_f1",
        "best_val_min_class_f1",
        "best_val_f1_std",
        "best_val_ema_balanced_f1",
        "test_accuracy",
        "test_empirical_error",
        "test_macro_precision",
        "test_macro_sensitivity",
        "test_macro_specificity",
        "test_macro_f1",
        "test_min_class_f1",
        "test_f1_std",
        "test_cohen_kappa",
        "test_mcc",
        "test_roc_auc_macro",
        "glioma_precision",
        "glioma_sensitivity",
        "glioma_specificity",
        "glioma_f1",
        "meningioma_precision",
        "meningioma_sensitivity",
        "meningioma_specificity",
        "meningioma_f1",
        "no_tumor_precision",
        "no_tumor_sensitivity",
        "no_tumor_specificity",
        "no_tumor_f1",
        "pituitary_precision",
        "pituitary_sensitivity",
        "pituitary_specificity",
        "pituitary_f1",
        *[f"cm_{r}{c}" for r in range(4) for c in range(4)],
    ]

    EPOCH_CSV_FIELDS = [
        "run_id",
        "stage",
        "experiment_name",
        "arch_family",
        "arch_hash",
        "conv_activation",
        "head_activation",
        "activation_name",
        "seed",
        "pipeline_signature",
        "epoch",
        "is_best_epoch",
        "duration_ms",
        "train_loss",
        "train_macro_f1",
        "val_loss",
        "val_macro_f1",
        "val_min_class_f1",
        "val_f1_std",
        "val_ema_balanced_f1",
    ]

    _INT_FIELDS = {
        "run_id",
        "num_stages",
        "num_conv_layers",
        "ref_param_count",
        "use_conv_bias",
        "seed",
        "train_per_class",
        "val_total",
        "test_total",
        "crop_to_brain",
        "n4_bias",
        "input_size",
        "aug_copies",
        "foreground_zscore",
        "epochs_completed",
        "best_epoch",
        "parameter_count",
        "epoch",
        "is_best_epoch",
        *(f"cm_{r}{c}" for r in range(4) for c in range(4)),
    }

    _STR_FIELDS = {
        "stage",
        "experiment_name",
        "arch_family",
        "arch_hash",
        "arch_topology",
        "final_spatial_size",
        "conv_activation",
        "head_activation",
        "activation_name",
        "aug_preset",
        "denoise_method",
        "edge_filter",
        "contrast_method",
        "intensity_norm",
        "feature_channels",
        "pipeline_signature",
    }

    _OPTIONAL_FLOAT_FIELDS = {
        "inference_time_ms_per_img",
        "test_accuracy",
        "test_empirical_error",
        "test_macro_precision",
        "test_macro_sensitivity",
        "test_macro_specificity",
        "test_macro_f1",
        "test_min_class_f1",
        "test_f1_std",
        "test_cohen_kappa",
        "test_mcc",
        "test_roc_auc_macro",
        "glioma_precision",
        "glioma_sensitivity",
        "glioma_specificity",
        "glioma_f1",
        "meningioma_precision",
        "meningioma_sensitivity",
        "meningioma_specificity",
        "meningioma_f1",
        "no_tumor_precision",
        "no_tumor_sensitivity",
        "no_tumor_specificity",
        "no_tumor_f1",
        "pituitary_precision",
        "pituitary_sensitivity",
        "pituitary_specificity",
        "pituitary_f1",
        "train_loss",
        "train_macro_f1",
        "val_loss",
        "val_macro_f1",
        "val_min_class_f1",
        "val_f1_std",
        "val_ema_balanced_f1",
    }

    def __init__(
        self,
        dataset_path: str,
        output_csv: str = "results/testbench_architectures_metrics.csv",
        epoch_csv: str | None = None,
        stats_csv: str | None = None,
        work_dir: str = "results/testbench_architecture_runs",
        *,
        train_per_class: int = 150,
        val_total: int = 1120,
        all_data: bool = False,
        input_size: int = 128,
        aug_copies: int = 2,
        aug_preset: str = "mri_full",
        crop_to_brain: bool = False,
        n4_bias: bool = False,
        denoise_method: str = "none",
        intensity_norm: str = "none",
        contrast_method: str = "none",
        edge_filter: str = "none",
        feature_channels: str = "none",
        foreground_zscore: bool = False,
        conv_activation: str = "relu",
        head_activation: str = "relu",
        use_conv_bias: bool = True,
        architectures: Sequence[str] | None = None,
        epochs: int = 60,
        batch_size: int = 64,
        learning_rate: float = 1e-3,
        weight_decay: float = 1e-4,
        dropout_rate: float = 0.25,
        drop_path_rate: float = 0.1,
        patience: int = 10,
        ema_alpha: float = 0.4,
        verify_top_k: int = 4,
        seeds: Sequence[int] = (42, 100, 2026),
        num_workers: int | None = None,
        resume: bool = True,
        mixed_precision: bool = False,
        xla: bool = False,
        verbose: int = 1,
    ) -> None:
        self.dataset_path = dataset_path
        self.output_csv = Path(output_csv)
        if epoch_csv is not None:
            self.epoch_csv = Path(epoch_csv)
        else:
            stem = self.output_csv.stem
            epoch_stem = (
                stem.replace("_metrics", "_epochs")
                if "_metrics" in stem
                else f"{stem}_epochs"
            )
            self.epoch_csv = self.output_csv.with_name(
                f"{epoch_stem}{self.output_csv.suffix or '.csv'}"
            )
        if stats_csv is not None:
            self.stats_csv = Path(stats_csv)
        else:
            self.stats_csv = self.output_csv.with_name(
                "architecture_statistical_comparison.csv"
            )

        self.work_dir = Path(work_dir)
        self.all_data = bool(all_data)
        self.train_per_class = int(train_per_class)
        self.val_total = int(val_total)
        self.input_size = int(input_size)
        self.aug_copies = int(aug_copies)
        self.aug_preset = str(aug_preset)
        self.conv_activation = str(conv_activation).strip()
        self.head_activation = str(head_activation).strip()
        self.use_conv_bias = bool(use_conv_bias)
        self.epochs = int(epochs)
        self.batch_size = int(batch_size)
        self.learning_rate = float(learning_rate)
        self.weight_decay = float(weight_decay)
        self.dropout_rate = float(dropout_rate)
        self.drop_path_rate = float(drop_path_rate)
        self.patience = int(patience)
        self.ema_alpha = float(ema_alpha)
        self.verify_top_k = max(2, int(verify_top_k))
        self.seeds = [int(s) for s in seeds] or [42]
        self.num_workers = max(1, int(num_workers or (os.cpu_count() or 4)))
        self.resume = bool(resume)
        self.mixed_precision = bool(mixed_precision)
        self.xla = bool(xla)
        self._mode_tag = ("+mp" if self.mixed_precision else "") + (
            "+xla" if self.xla else ""
        )
        self.verbose = int(verbose)

        preset_map = {_norm_key(p.name): p for p in ARCHITECTURE_PRESETS}
        if architectures:
            selected: List[ArchPreset] = []
            for raw_name in architectures:
                key = _norm_key(raw_name)
                if key not in preset_map:
                    raise ValueError(
                        f"Unknown architecture '{raw_name}'. Available: "
                        f"{[p.name for p in ARCHITECTURE_PRESETS]}"
                    )
                preset = preset_map[key]
                if preset not in selected:
                    selected.append(preset)
            self._presets: tuple[ArchPreset, ...] = tuple(selected)
        else:
            self._presets = ARCHITECTURE_PRESETS

        self._base_preprocess = ExperimentSpec(
            stage="prep",
            name="architecture_pipeline",
            crop_to_brain=bool(crop_to_brain),
            n4_bias=bool(n4_bias),
            input_size=self.input_size,
            aug_copies=self.aug_copies,
            aug_preset=self.aug_preset,
            denoise_method=str(denoise_method),
            intensity_norm=str(intensity_norm),
            contrast_method=str(contrast_method),
            edge_filter=str(edge_filter),
            feature_channels=str(feature_channels),
            foreground_zscore=bool(foreground_zscore),
            seed=self.seeds[0],
        )

        self._class_order = list(TumorClass)
        self._prep_engine = self._build_prep_engine(self.train_per_class)
        tf.config.optimizer.set_jit(False)

        for p in (
            self.output_csv.parent,
            self.epoch_csv.parent,
            self.stats_csv.parent,
            self.work_dir,
        ):
            p.mkdir(parents=True, exist_ok=True)

        self._prepared_arrays_cache: dict[tuple[int, bool], tuple] = {}
        self._effective_train_per_class: dict[int, int] = {}

        self._baseline_name: str = self.BASELINE_NAME
        self._baseline_ema: float | None = None
        self._current_max_ema: float | None = None
        self._current_max_name: str = ""
        self._verify_base_f1_by_seed: dict[int, float] = {}
        self._verify_max_f1_by_seed: dict[int, tuple[float, str]] = {}

        self._suite_start = time.perf_counter()
        self._run_counter = 0
        self._all_csv_keys: set[tuple[str, str, int]] = set()
        self._completed_runs: dict[tuple[str, str, int], dict] = {}
        self._completed_by_sig: dict[tuple[str, int], dict] = {}
        self._run_dirs_by_sig: dict[tuple[str, int], Path] = {}

        if self.resume:
            self._load_and_sanitize_existing_results()
            self._sanitize_existing_epoch_results()
        else:
            for p in (self.output_csv, self.epoch_csv, self.stats_csv):
                if p.exists():
                    p.unlink()

    def _build_prep_engine(self, per_class_cap: int) -> Testbench:
        return Testbench(
            dataset_path=self.dataset_path,
            output_csv=str(self.work_dir / "_prep_helper.csv"),
            work_dir=str(self.work_dir),
            train_per_class=int(per_class_cap),
            val_total=self.val_total,
            input_size=self.input_size,
            aug_copies=self.aug_copies,
            seeds=self.seeds,
            batch_size=self.batch_size,
            num_workers=self.num_workers,
            resume=False,
            verbose=self.verbose,
        )

    def _suite_elapsed_str(self) -> str:
        return _format_duration(time.perf_counter() - self._suite_start)

    def _log(self, msg: str, level: int = 1) -> None:
        if self.verbose >= level:
            print(msg, flush=True)

    def _make_experiment_spec(
        self, preset: ArchPreset, stage: str, seed: int, prep_sig: str
    ) -> ArchExperimentSpec:
        in_channels = self._base_preprocess.num_channels()
        n_classes = len(self._class_order)

        if preset.kind == "modern":
            num_stages, num_convs, final_spatial, macs_m = estimate_modern_arch_stats(
                preset.name, self.input_size, in_channels, n_classes
            )
            native_act = preset.native_activation or "gelu"
            arch_hash = _hash_payload(
                {
                    "kind": "modern",
                    "name": preset.name,
                    "in_channels": in_channels,
                    "num_classes": n_classes,
                    "input_size": self.input_size,
                    "drop_path_rate": round(self.drop_path_rate, 6),
                }
            )
            return ArchExperimentSpec(
                stage=stage,
                name=preset.name,
                family=preset.family,
                kind="modern",
                architecture=None,
                in_channels=in_channels,
                arch_hash=arch_hash,
                arch_topology=preset.topology_label or preset.name,
                num_stages=num_stages,
                num_conv_layers=num_convs,
                final_spatial_size=final_spatial,
                estimated_macs_m=macs_m,
                ref_param_count=preset.ref_param_count,
                conv_activation=native_act,
                head_activation=native_act,
                dropout_rate=self.dropout_rate,
                drop_path_rate=self.drop_path_rate,
                use_conv_bias=False,
                preprocess_sig=prep_sig,
                seed=int(seed),
            )

        arch = preset.build_spec(
            in_channels=in_channels,
            conv_activation=self.conv_activation,
            head_activation=self.head_activation,
            use_conv_bias=self.use_conv_bias,
        )
        num_stages, num_convs, final_spatial, macs_m = _estimate_arch_stats(
            arch, self.input_size, n_classes
        )
        return ArchExperimentSpec(
            stage=stage,
            name=preset.name,
            family=preset.family,
            kind="cnn",
            architecture=arch,
            in_channels=in_channels,
            arch_hash=_hash_payload(arch.to_dict()),
            arch_topology=_format_topology(arch),
            num_stages=num_stages,
            num_conv_layers=num_convs,
            final_spatial_size=final_spatial,
            estimated_macs_m=macs_m,
            ref_param_count=preset.ref_param_count,
            conv_activation=self.conv_activation,
            head_activation=self.head_activation,
            dropout_rate=self.dropout_rate,
            drop_path_rate=0.0,
            use_conv_bias=self.use_conv_bias,
            preprocess_sig=prep_sig,
            seed=int(seed),
        )

    def _row_matches_spec(self, row: dict, spec: ArchExperimentSpec) -> bool:
        prep = self._base_preprocess
        return (
            str(row.get("arch_hash", "")) == spec.arch_hash
            and _norm_key(row.get("conv_activation")) == _norm_key(spec.conv_activation)
            and _norm_key(row.get("head_activation")) == _norm_key(spec.head_activation)
            and abs(float(row.get("dropout_rate", -1.0)) - spec.dropout_rate) <= 1e-9
            and int(row.get("use_conv_bias", -1)) == int(spec.use_conv_bias)
            and int(row.get("crop_to_brain", -1)) == int(prep.crop_to_brain)
            and int(row.get("n4_bias", -1)) == int(prep.n4_bias)
            and int(row.get("input_size", -1)) == int(prep.input_size)
            and int(row.get("aug_copies", -1)) == int(prep.aug_copies)
            and str(row.get("aug_preset", "")) == str(prep.aug_preset)
            and str(row.get("denoise_method", "")) == str(prep.denoise_method)
            and str(row.get("edge_filter", "")) == str(prep.edge_filter)
            and str(row.get("contrast_method", "")) == str(prep.contrast_method)
            and str(row.get("intensity_norm", "")) == str(prep.intensity_norm)
            and str(row.get("feature_channels", "")) == str(prep.feature_channels)
            and int(row.get("foreground_zscore", -1)) == int(prep.foreground_zscore)
            and str(row.get("pipeline_signature", "")) == prep.pipeline_signature()
            and int(row.get("val_total", -1)) == int(self.val_total)
        )

    @staticmethod
    def _verify_split_disjoint(split) -> None:
        train_paths = {os.path.realpath(r.imagePath) for r in split.getTrainingSet()}
        val_paths = {os.path.realpath(r.imagePath) for r in split.getValidationSet()}
        test_paths = {os.path.realpath(r.imagePath) for r in split.getTestSet()}
        if train_paths & val_paths:
            raise ValueError("Train/val path overlap detected in ArchitectureTestbench split.")
        if (train_paths | val_paths) & test_paths:
            raise ValueError("Test path leaked into train/val in ArchitectureTestbench split.")

    def _archive_incompatible_csv(self, csv_path: Path) -> None:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        backup_path = csv_path.with_name(f"{csv_path.stem}.legacy_{ts}{csv_path.suffix}")
        os.replace(csv_path, backup_path)
        self._log(f"[RESUME] Archived incompatible CSV '{csv_path}' -> '{backup_path}'.")

    def _parse_csv_row(
        self, raw_row: dict, expected_fields: Sequence[str]
    ) -> dict | None:
        if None in raw_row:
            return None
        parsed: dict = {}
        for field in expected_fields:
            if field not in raw_row or raw_row[field] is None:
                return None
            val = raw_row[field]
            if field in self._STR_FIELDS:
                if val == "":
                    return None
                parsed[field] = str(val)
            elif field in self._INT_FIELDS:
                try:
                    parsed[field] = int(val)
                except (ValueError, TypeError):
                    return None
            else:
                if field in self._OPTIONAL_FLOAT_FIELDS and val == "":
                    parsed[field] = ""
                else:
                    try:
                        fval = float(val)
                        if not math.isfinite(fval):
                            return None
                        parsed[field] = fval
                    except (ValueError, TypeError):
                        return None
        return parsed

    def _load_and_sanitize_existing_results(self) -> None:
        if not self.output_csv.exists() or self.output_csv.stat().st_size == 0:
            return
        valid_rows: List[dict] = []
        had_corrupt = False
        with self.output_csv.open("r", newline="", encoding="utf-8") as fh:
            reader = csv.DictReader(fh)
            if reader.fieldnames != self.CSV_FIELDS:
                fh.close()
                self._archive_incompatible_csv(self.output_csv)
                return
            for raw_row in reader:
                parsed = self._parse_csv_row(raw_row, self.CSV_FIELDS)
                if parsed is None:
                    had_corrupt = True
                    continue
                valid_rows.append(parsed)

        if had_corrupt:
            tmp = self.output_csv.with_suffix(".csv.tmp")
            with tmp.open("w", newline="", encoding="utf-8") as fh:
                w = csv.DictWriter(fh, fieldnames=self.CSV_FIELDS)
                w.writeheader()
                w.writerows(valid_rows)
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp, self.output_csv)

        for row in valid_rows:
            self._register_completed_row(row)
        if valid_rows:
            self._log(
                f"[RESUME] Loaded {len(valid_rows)} completed run(s) from '{self.output_csv}'."
            )

    def _register_completed_row(self, row: dict) -> None:
        key = (row["stage"], row["experiment_name"], int(row["seed"]))
        self._all_csv_keys.add(key)
        self._completed_runs[key] = row
        cfg_sig = (
            f"arch={row['arch_hash']}|"
            f"conv_act={row['conv_activation']}|head_act={row['head_activation']}|"
            f"drop={float(row['dropout_rate']):.6g}|"
            f"aug={int(row['aug_copies'])}:{row['aug_preset']}|{row['pipeline_signature']}"
        )
        self._completed_by_sig[(cfg_sig, int(row["seed"]))] = row
        run_id = int(row["run_id"])
        self._run_counter = max(self._run_counter, run_id)
        safe_name = row["experiment_name"].replace("+", "_plus_").replace(" ", "_")
        cand_dir = (
            self.work_dir
            / f"run_{run_id:04d}_{row['stage']}_{safe_name}_s{int(row['seed'])}"
        )
        if cand_dir.exists():
            self._run_dirs_by_sig[(cfg_sig, int(row["seed"]))] = cand_dir

    def _sanitize_existing_epoch_results(self) -> None:
        if not self.epoch_csv.exists() or self.epoch_csv.stat().st_size == 0:
            return
        valid_rows: List[dict] = []
        needs_rewrite = False
        with self.epoch_csv.open("r", newline="", encoding="utf-8") as fh:
            reader = csv.DictReader(fh)
            if reader.fieldnames != self.EPOCH_CSV_FIELDS:
                fh.close()
                self._archive_incompatible_csv(self.epoch_csv)
                return
            for raw_row in reader:
                parsed = self._parse_csv_row(raw_row, self.EPOCH_CSV_FIELDS)
                if parsed is None or (
                    parsed["stage"],
                    parsed["experiment_name"],
                    int(parsed["seed"]),
                ) not in self._all_csv_keys:
                    needs_rewrite = True
                    continue
                valid_rows.append(parsed)

        if needs_rewrite:
            tmp = self.epoch_csv.with_suffix(".csv.tmp")
            with tmp.open("w", newline="", encoding="utf-8") as fh:
                w = csv.DictWriter(fh, fieldnames=self.EPOCH_CSV_FIELDS)
                w.writeheader()
                w.writerows(valid_rows)
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp, self.epoch_csv)

    def _append_csv_rows(
        self, path: Path, fieldnames: Sequence[str], rows: List[dict]
    ) -> None:
        if not rows:
            return
        write_header = (not path.exists()) or path.stat().st_size == 0
        with path.open("a", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=fieldnames)
            if write_header:
                writer.writeheader()
            writer.writerows(rows)
            fh.flush()
            os.fsync(fh.fileno())

    def _build_split_for_seed(self, seed: int):
        n_classes = max(1, len(self._class_order))
        engine = self._prep_engine

        if not self.all_data:
            split = engine.build_stratified_split(seed)
            self._verify_split_disjoint(split)
            self._effective_train_per_class[seed] = int(
                len(split.getTrainingSet()) // n_classes
            )
            return split

        lo, hi = 1, 100_000
        best_per_class = 0
        best_split = None
        while lo <= hi:
            mid = (lo + hi) // 2
            engine.train_per_class = mid
            engine._splits_by_seed.pop(seed, None)
            try:
                candidate = engine.build_stratified_split(seed)
            except ValueError:
                hi = mid - 1
                continue
            best_per_class = mid
            best_split = candidate
            lo = mid + 1

        if best_split is None:
            raise ValueError(
                "No valid stratified split found (dataset too small for val_total)."
            )

        self._verify_split_disjoint(best_split)
        engine.train_per_class = best_per_class
        engine._splits_by_seed[seed] = best_split
        self._effective_train_per_class[seed] = int(
            len(best_split.getTrainingSet()) // n_classes
        )
        return best_split

    def _get_seed_arrays(self, seed: int, *, include_test: bool) -> tuple:
        key = (int(seed), bool(include_test))
        if key in self._prepared_arrays_cache:
            return self._prepared_arrays_cache[key]

        if not include_test and (int(seed), True) in self._prepared_arrays_cache:
            return self._prepared_arrays_cache[(int(seed), True)]

        stale_keys = [k for k in self._prepared_arrays_cache if k[0] != int(seed)]
        for k in stale_keys:
            del self._prepared_arrays_cache[k]
        if stale_keys:
            gc.collect()

        split = self._build_split_for_seed(int(seed))
        prep_spec = replace(self._base_preprocess, seed=int(seed))
        arrays = self._prep_engine._prepare_split_arrays(
            split, prep_spec, include_test=include_test
        )
        self._prepared_arrays_cache[key] = arrays
        return arrays

    def _build_model(
        self, spec: ArchExperimentSpec, mean: float, std: float
    ) -> tuple[tf.keras.Model, ModelConfig | None, dict | None, int]:
        class_names = [c.name for c in self._class_order]
        n_classes = len(class_names)

        if spec.kind == "modern":
            model = build_modern_architecture(
                spec.name,
                num_classes=n_classes,
                dropout_rate=spec.dropout_rate,
                drop_path_rate=spec.drop_path_rate,
            )
            dummy = tf.zeros(
                (1, self.input_size, self.input_size, spec.in_channels),
                dtype=tf.float32,
            )
            model(dummy, training=False)
            actual_params = int(model.count_params())

            if (
                spec.in_channels == 1
                and self.input_size == 128
                and n_classes == 4
                and actual_params != spec.ref_param_count
            ):
                raise RuntimeError(
                    f"Parameter mismatch for '{spec.name}': built {actual_params:,}, "
                    f"expected {spec.ref_param_count:,}."
                )

            modern_meta = {
                "arch_kind": "modern",
                "arch_name": spec.name,
                "arch_family": spec.family,
                "arch_hash": spec.arch_hash,
                "input_width": int(self.input_size),
                "input_height": int(self.input_size),
                "in_channels": int(spec.in_channels),
                "num_classes": n_classes,
                "class_names": class_names,
                "normalization_mean": float(mean),
                "normalization_std": float(std),
                "dropout_rate": float(spec.dropout_rate),
                "drop_path_rate": float(spec.drop_path_rate),
                "random_seed": int(spec.seed),
                "epochs_trained": 0,
                "parameter_count": actual_params,
            }
            return model, None, modern_meta, actual_params

        assert spec.architecture is not None
        cfg = ModelConfig(
            inputWidth=int(self.input_size),
            inputHeight=int(self.input_size),
            classNames=class_names,
            filterCounts=spec.architecture.filter_counts,
            normalizationMean=float(mean),
            normalizationStd=float(std),
            randomSeed=int(spec.seed),
            epochsTrained=0,
            parameterCount=0,
            architecture=spec.architecture,
        )
        model = CNNClassifier(
            cfg,
            architecture=spec.architecture,
            dropoutRate=spec.dropout_rate,
            activation=spec.activation_arg,
            l2=0.0,
        )
        dummy = tf.zeros(
            (1, self.input_size, self.input_size, spec.architecture.in_channels),
            dtype=tf.float32,
        )
        model(dummy, training=False)

        actual_params = int(model.count_params())
        if (
            spec.use_conv_bias
            and spec.architecture.in_channels == 1
            and self.input_size == 128
            and n_classes == 4
            and _is_param_free_activation(spec.conv_activation)
            and _is_param_free_activation(spec.head_activation)
            and actual_params != spec.ref_param_count
        ):
            raise RuntimeError(
                f"Parameter mismatch for '{spec.name}': built {actual_params:,}, "
                f"expected diagram count {spec.ref_param_count:,}."
            )

        cfg.architecture = model.architecture
        cfg.parameterCount = actual_params
        return model, cfg, None, actual_params

    def _train_and_evaluate_spec(
        self, spec: ArchExperimentSpec, run_id: int, *, include_test: bool = False
    ) -> dict:
        tf.keras.utils.set_random_seed(spec.seed)
        np.random.seed(spec.seed)
        random.seed(spec.seed)

        n_classes = len(self._class_order)
        X_train, y_train, X_val, y_val, X_test, y_test, mean, std = (
            self._get_seed_arrays(spec.seed, include_test=include_test)
        )
        effective_tpc = self._effective_train_per_class.get(
            spec.seed, int(len(y_train) // max(1, n_classes))
        )

        safe_name = spec.name.replace("+", "_plus_").replace(" ", "_")
        run_dir = (
            self.work_dir / f"run_{run_id:04d}_{spec.stage}_{safe_name}_s{spec.seed}"
        )
        repo = _ArchitectureRepository(run_dir)
        model = None
        optimizer = None
        best_model = None
        X_train_t = None
        y_train_t = None
        X_val_t = None
        y_val_t = None

        try:
            tf.keras.mixed_precision.set_global_policy(
                "mixed_float16" if self.mixed_precision else "float32"
            )
            model, model_cfg, modern_meta, actual_params = self._build_model(
                spec, mean, std
            )

            X_train_t = tf.constant(X_train, dtype=tf.float32)
            y_train_t = tf.constant(y_train, dtype=tf.int32)
            X_val_t = tf.constant(X_val, dtype=tf.float32)
            y_val_t = tf.constant(y_val, dtype=tf.int32)

            copies = max(0, int(self.aug_copies))
            use_aug = copies > 0 and self.aug_preset.strip().lower() != "none"
            n_base = int(X_train.shape[0])
            n_train_total = n_base * (copies + 1) if use_aug else n_base
            n_val_total = int(X_val.shape[0])
            batch_size = int(self.batch_size)
            steps_per_epoch = max(1, math.ceil(n_train_total / batch_size))

            lr_schedule = tf.keras.optimizers.schedules.CosineDecay(
                initial_learning_rate=self.learning_rate,
                decay_steps=max(1, self.epochs * steps_per_epoch),
                alpha=0.01,
            )
            optimizer = tf.keras.optimizers.AdamW(
                learning_rate=lr_schedule,
                weight_decay=self.weight_decay,
                clipnorm=1.0,
            )
            if self.mixed_precision:
                optimizer = tf.keras.mixed_precision.LossScaleOptimizer(optimizer)
            if self.mixed_precision or self.xla:
                optimizer.build(model.trainable_variables)
            ce_loss = tf.keras.losses.CategoricalCrossentropy(from_logits=True)

            @tf.function(jit_compile=True if self.xla else None)
            def _train_step(bx, by):
                with tf.GradientTape() as tape:
                    logits = tf.cast(model(bx, training=True), tf.float32)
                    loss = ce_loss(tf.one_hot(by, depth=n_classes), logits)
                    if model.losses:
                        loss = loss + tf.add_n(
                            [tf.cast(v, tf.float32) for v in model.losses]
                        )
                    target = (
                        optimizer.scale_loss(loss) if self.mixed_precision else loss
                    )
                grads = tape.gradient(target, model.trainable_variables)
                grads_and_vars = [
                    (g, v)
                    for g, v in zip(grads, model.trainable_variables)
                    if g is not None
                ]
                optimizer.apply_gradients(grads_and_vars)
                return loss, logits

            @tf.function
            def _run_train_epoch():
                shuffled_idx = tf.random.shuffle(tf.range(n_train_total, dtype=tf.int32))
                loss_sum = tf.constant(0.0, dtype=tf.float64)
                batches = tf.constant(0, dtype=tf.int32)
                cm = tf.zeros((n_classes, n_classes), dtype=tf.int64)

                for start in tf.range(0, n_train_total, batch_size):
                    end = tf.minimum(start + batch_size, n_train_total)
                    b_idx = shuffled_idx[start:end]
                    img_idx = tf.math.floormod(b_idx, n_base)
                    bx = tf.gather(X_train_t, img_idx)
                    by = tf.gather(y_train_t, img_idx)

                    if use_aug:
                        is_aug = tf.reshape(b_idx >= n_base, [-1, 1, 1, 1])
                        bx = tf.where(
                            is_aug,
                            Testbench._augment_batch_gpu(bx, self.aug_preset),
                            bx,
                        )

                    bx.set_shape(tf.TensorShape([None]).concatenate(X_train_t.shape[1:]))
                    loss, logits = _train_step(bx, by)

                    loss_sum += tf.cast(loss, tf.float64)
                    batches += 1
                    preds = tf.argmax(logits, axis=-1, output_type=tf.int32)
                    cm += tf.math.confusion_matrix(
                        by, preds, num_classes=n_classes, dtype=tf.int64
                    )

                return loss_sum / tf.cast(tf.maximum(1, batches), tf.float64), cm

            @tf.function
            def _run_val_epoch():
                loss_sum = tf.constant(0.0, dtype=tf.float64)
                batches = tf.constant(0, dtype=tf.int32)
                cm = tf.zeros((n_classes, n_classes), dtype=tf.int64)

                for start in tf.range(0, n_val_total, batch_size):
                    end = tf.minimum(start + batch_size, n_val_total)
                    bx = X_val_t[start:end]
                    by = y_val_t[start:end]
                    logits = tf.cast(model(bx, training=False), tf.float32)
                    loss = ce_loss(tf.one_hot(by, depth=n_classes), logits)

                    loss_sum += tf.cast(loss, tf.float64)
                    batches += 1
                    preds = tf.argmax(logits, axis=-1, output_type=tf.int32)
                    cm += tf.math.confusion_matrix(
                        by, preds, num_classes=n_classes, dtype=tf.int64
                    )

                return loss_sum / tf.cast(tf.maximum(1, batches), tf.float64), cm

            best_ema_bal = -1.0
            best_val_macro = -1.0
            best_val_min_c = -1.0
            best_val_std = 0.0
            best_val_loss = float("inf")
            best_epoch = 0
            ema_raw = 0.0
            epochs_no_improve = 0
            epoch_rows: List[dict] = []
            epoch_durations_ms: List[float] = []
            final_train_loss = 0.0

            prep = self._base_preprocess
            train_t0 = time.perf_counter()
            for epoch in range(1, self.epochs + 1):
                ep_t0 = time.perf_counter()

                tr_loss_t, tr_cm_t = _run_train_epoch()
                val_loss_t, val_cm_t = _run_val_epoch()

                train_loss = float(tr_loss_t.numpy())
                val_loss = float(val_loss_t.numpy())
                ep_ms = (time.perf_counter() - ep_t0) * 1000.0
                epoch_durations_ms.append(ep_ms)
                final_train_loss = train_loss

                if not math.isfinite(train_loss) or not math.isfinite(val_loss):
                    break

                tr_cm = tr_cm_t.numpy()
                val_cm = val_cm_t.numpy()

                train_macro, _, _, _ = Testbench._class_f1_stats_from_cm(tr_cm)
                val_macro, val_min_c, val_std, val_bal = Testbench._class_f1_stats_from_cm(
                    val_cm
                )

                ema_raw = self.ema_alpha * val_bal + (1.0 - self.ema_alpha) * ema_raw
                ema_bal = ema_raw / (1.0 - (1.0 - self.ema_alpha) ** epoch)

                is_best = (ema_bal > best_ema_bal + 1e-5) or (
                    abs(ema_bal - best_ema_bal) <= 1e-5 and val_loss < best_val_loss
                )
                if is_best:
                    best_ema_bal = ema_bal
                    best_val_macro = val_macro
                    best_val_min_c = val_min_c
                    best_val_std = val_std
                    best_val_loss = val_loss
                    best_epoch = epoch
                    epochs_no_improve = 0
                    model.save_weights(repo.getCheckpointPath())
                    if model_cfg is not None:
                        model_cfg.epochsTrained = epoch
                        repo.saveConfig(model_cfg)
                    elif modern_meta is not None:
                        modern_meta["epochs_trained"] = epoch
                        repo.saveModernConfig(modern_meta)
                else:
                    epochs_no_improve += 1

                epoch_rows.append(
                    {
                        "run_id": run_id,
                        "stage": spec.stage,
                        "experiment_name": spec.name,
                        "arch_family": spec.family,
                        "arch_hash": spec.arch_hash,
                        "conv_activation": spec.conv_activation,
                        "head_activation": spec.head_activation,
                        "activation_name": spec.activation_label,
                        "seed": spec.seed,
                        "pipeline_signature": prep.pipeline_signature(),
                        "epoch": epoch,
                        "is_best_epoch": int(is_best),
                        "duration_ms": round(ep_ms, 2),
                        "train_loss": round(_fin(train_loss), 6),
                        "train_macro_f1": round(train_macro, 6),
                        "val_loss": round(_fin(val_loss), 6),
                        "val_macro_f1": round(val_macro, 6),
                        "val_min_class_f1": round(val_min_c, 6),
                        "val_f1_std": round(val_std, 6),
                        "val_ema_balanced_f1": round(ema_bal, 6),
                    }
                )

                self._log(
                    f"      ep {epoch:02d}/{self.epochs:02d} ({ep_ms:5.0f}ms) | "
                    f"tr_loss={train_loss:.4f} | val_f1={val_macro:.4f} "
                    f"min_c={val_min_c:.4f} f1_ema={ema_bal:.4f}{'*' if is_best else ''}",
                    level=2,
                )

                if epoch >= 10 and epochs_no_improve >= self.patience:
                    break

            if best_epoch == 0:
                raise RuntimeError(
                    f"Training diverged for {spec.stage}/{spec.name} (seed={spec.seed}); "
                    f"no finite checkpoint saved."
                )

            train_time_s = time.perf_counter() - train_t0
            epochs_completed = len(epoch_rows)

            if include_test and X_test is not None and y_test is not None:
                tf.keras.mixed_precision.set_global_policy("float32")
                best_model = repo.loadModel(
                    spec=spec,
                    config=model_cfg,
                    input_size=self.input_size,
                    num_classes=n_classes,
                )
                test_metrics = self._prep_engine._evaluate_test_set(
                    best_model, X_test, y_test
                )
            else:
                test_metrics = Testbench._empty_test_metrics()

            summary_row = {
                "run_id": run_id,
                "stage": spec.stage,
                "experiment_name": spec.name,
                "arch_family": spec.family,
                "arch_hash": spec.arch_hash,
                "arch_topology": spec.arch_topology,
                "num_stages": spec.num_stages,
                "num_conv_layers": spec.num_conv_layers,
                "final_spatial_size": spec.final_spatial_size,
                "estimated_macs_m": spec.estimated_macs_m,
                "ref_param_count": spec.ref_param_count,
                "conv_activation": spec.conv_activation,
                "head_activation": spec.head_activation,
                "activation_name": spec.activation_label,
                "dropout_rate": spec.dropout_rate,
                "use_conv_bias": int(spec.use_conv_bias),
                "seed": spec.seed,
                "train_per_class": effective_tpc,
                "val_total": int(X_val.shape[0]),
                "crop_to_brain": int(prep.crop_to_brain),
                "n4_bias": int(prep.n4_bias),
                "input_size": int(prep.input_size),
                "aug_copies": int(prep.aug_copies),
                "aug_preset": prep.aug_preset,
                "denoise_method": prep.denoise_method,
                "edge_filter": prep.edge_filter,
                "contrast_method": prep.contrast_method,
                "intensity_norm": prep.intensity_norm,
                "feature_channels": prep.feature_channels,
                "foreground_zscore": int(prep.foreground_zscore),
                "pipeline_signature": prep.pipeline_signature(),
                "epochs_completed": epochs_completed,
                "best_epoch": best_epoch,
                "train_time_s": round(train_time_s, 3),
                "mean_epoch_ms": round(float(np.mean(epoch_durations_ms)), 2),
                "parameter_count": actual_params,
                "final_train_loss": round(_fin(final_train_loss), 6),
                "best_val_loss": round(_fin(best_val_loss), 6),
                "best_val_macro_f1": round(best_val_macro, 6),
                "best_val_min_class_f1": round(best_val_min_c, 6),
                "best_val_f1_std": round(best_val_std, 6),
                "best_val_ema_balanced_f1": round(best_ema_bal, 6),
                **test_metrics,
            }

            self._append_csv_rows(self.epoch_csv, self.EPOCH_CSV_FIELDS, epoch_rows)
            self._append_csv_rows(self.output_csv, self.CSV_FIELDS, [summary_row])
            self._register_completed_row(summary_row)
            return summary_row
        finally:
            del best_model, model, optimizer, X_train_t, y_train_t, X_val_t, y_val_t
            tf.keras.mixed_precision.set_global_policy("float32")
            tf.keras.backend.clear_session()
            gc.collect()

    def _format_val_comparison(self, name: str, ema: float) -> str:
        if name == self._baseline_name or self._baseline_ema is None:
            self._baseline_ema = ema
            if self._current_max_ema is None or ema >= self._current_max_ema:
                self._current_max_ema = ema
                self._current_max_name = name
            return "[BASELINE] Δ Base=+0.0000 | Δ Max=+0.0000"

        delta_base = ema - self._baseline_ema
        prev_max = self._current_max_ema if self._current_max_ema is not None else ema
        prev_name = self._current_max_name or self._baseline_name
        delta_max = ema - prev_max

        if ema > prev_max + 1e-6:
            self._current_max_ema = ema
            self._current_max_name = name
            return f"Δ Base={delta_base:+.4f} | Δ Max={delta_max:+.4f} [NEW MAX vs {prev_name}]"
        return (
            f"Δ Base={delta_base:+.4f} | Δ Max={delta_max:+.4f} "
            f"(max: {prev_name}={prev_max:.4f})"
        )

    def _format_test_comparison(self, name: str, seed: int, test_f1: float) -> str:
        if name == self._baseline_name or seed not in self._verify_base_f1_by_seed:
            self._verify_base_f1_by_seed[seed] = test_f1
            self._verify_max_f1_by_seed[seed] = (test_f1, name)
            return f"[BASELINE s={seed}] Δ Base=+0.0000 | Δ Max=+0.0000"

        base_f1 = self._verify_base_f1_by_seed[seed]
        prev_max, prev_name = self._verify_max_f1_by_seed[seed]
        delta_base = test_f1 - base_f1
        delta_max = test_f1 - prev_max

        if test_f1 > prev_max + 1e-6:
            self._verify_max_f1_by_seed[seed] = (test_f1, name)
            return (
                f"Δ Base(s={seed})={delta_base:+.4f} | "
                f"Δ Max(s={seed})={delta_max:+.4f} [NEW SEED MAX vs {prev_name}]"
            )
        return (
            f"Δ Base(s={seed})={delta_base:+.4f} | "
            f"Δ Max(s={seed})={delta_max:+.4f} (max: {prev_name}={prev_max:.4f})"
        )

    def _run_or_reuse_spec(
        self, spec: ArchExperimentSpec, *, include_test: bool = False
    ) -> dict:
        exact_key = (spec.stage, spec.name, int(spec.seed))
        if exact_key in self._completed_runs:
            row = self._completed_runs[exact_key]
            if self._row_matches_spec(row, spec) and (
                not include_test or int(row.get("test_total", 0)) > 0
            ):
                ema = float(row["best_val_ema_balanced_f1"])
                if include_test:
                    tf1 = float(row["test_macro_f1"])
                    cmp_str = self._format_test_comparison(spec.name, int(spec.seed), tf1)
                    self._log(
                        f"  [CACHED] {spec.stage}/{spec.name} (s={spec.seed}) -> "
                        f"test_f1={tf1:.4f} (min_c={row['test_min_class_f1']:.4f}) | {cmp_str}"
                    )
                else:
                    cmp_str = self._format_val_comparison(spec.name, ema)
                    self._log(
                        f"  [CACHED] {spec.stage}/{spec.name} (s={spec.seed}) -> "
                        f"f1_ema={ema:.4f} | {cmp_str}"
                    )
                return row

        sig_key = (spec.config_signature(), int(spec.seed))
        if sig_key in self._completed_by_sig:
            prior = self._completed_by_sig[sig_key]
            if self._row_matches_spec(prior, spec):
                if (
                    include_test
                    and int(prior.get("test_total", 0)) == 0
                    and sig_key in self._run_dirs_by_sig
                ):
                    self._run_counter += 1
                    run_id = self._run_counter
                    self._log(
                        f"\n[RUN {run_id:02d}] {spec.stage} :: {spec.name} "
                        f"(seed={spec.seed}) [test eval on saved weights]"
                    )
                    _, _, _, _, X_test, y_test, _, _ = self._get_seed_arrays(
                        spec.seed, include_test=True
                    )
                    repo = _ArchitectureRepository(self._run_dirs_by_sig[sig_key])
                    best_model = None
                    try:
                        best_model = repo.loadModel(
                            spec=spec,
                            input_size=self.input_size,
                            num_classes=len(self._class_order),
                        )
                        test_metrics = self._prep_engine._evaluate_test_set(
                            best_model, X_test, y_test
                        )
                    finally:
                        del best_model
                        tf.keras.backend.clear_session()
                        gc.collect()

                    cloned = dict(prior)
                    cloned["run_id"] = run_id
                    cloned["stage"] = spec.stage
                    cloned["experiment_name"] = spec.name
                    cloned.update(test_metrics)
                    self._append_csv_rows(self.output_csv, self.CSV_FIELDS, [cloned])
                    self._register_completed_row(cloned)

                    tf1 = float(cloned["test_macro_f1"])
                    cmp_str = self._format_test_comparison(spec.name, int(spec.seed), tf1)
                    self._log(
                        f"  -> Test F1={tf1:.4f} | min_c={cloned['test_min_class_f1']:.4f} | "
                        f"MCC={cloned['test_mcc']:.4f} | {cmp_str}"
                    )
                    return cloned

                if not include_test or int(prior.get("test_total", 0)) > 0:
                    self._run_counter += 1
                    cloned = dict(prior)
                    cloned["run_id"] = self._run_counter
                    cloned["stage"] = spec.stage
                    cloned["experiment_name"] = spec.name
                    self._append_csv_rows(self.output_csv, self.CSV_FIELDS, [cloned])
                    self._register_completed_row(cloned)

                    ema = float(cloned["best_val_ema_balanced_f1"])
                    if include_test:
                        tf1 = float(cloned["test_macro_f1"])
                        cmp_str = self._format_test_comparison(spec.name, int(spec.seed), tf1)
                        self._log(
                            f"  [REUSED] {spec.stage}/{spec.name} (s={spec.seed}) -> "
                            f"test_f1={tf1:.4f} | {cmp_str}"
                        )
                    else:
                        cmp_str = self._format_val_comparison(spec.name, ema)
                        self._log(
                            f"  [REUSED] {spec.stage}/{spec.name} (s={spec.seed}) -> "
                            f"f1_ema={ema:.4f} | {cmp_str}"
                        )
                    return cloned

        self._run_counter += 1
        run_id = self._run_counter
        self._log(
            f"\n[RUN {run_id:02d}] {spec.stage} :: {spec.name} "
            f"[{spec.arch_topology}, convs={spec.num_conv_layers}, "
            f"out={spec.final_spatial_size}, macs={spec.estimated_macs_m:.2f}M, "
            f"act={spec.activation_label}, seed={spec.seed}] "
            f"[elapsed {self._suite_elapsed_str()}]"
        )
        row = self._train_and_evaluate_spec(spec, run_id, include_test=include_test)
        ema = float(row["best_val_ema_balanced_f1"])

        if include_test:
            tf1 = float(row["test_macro_f1"])
            cmp_str = self._format_test_comparison(spec.name, int(spec.seed), tf1)
            self._log(
                f"  -> Done in {row['train_time_s']:.1f}s "
                f"(ep={row['best_epoch']}/{row['epochs_completed']}, params={row['parameter_count']:,}) | "
                f"val_f1={row['best_val_macro_f1']:.4f} | f1_ema={ema:.4f} | "
                f"test_f1={tf1:.4f} | min_c={row['test_min_class_f1']:.4f} | {cmp_str}"
            )
        else:
            cmp_str = self._format_val_comparison(spec.name, ema)
            self._log(
                f"  -> Done in {row['train_time_s']:.1f}s "
                f"(ep={row['best_epoch']}/{row['epochs_completed']}, params={row['parameter_count']:,}) | "
                f"val_f1={row['best_val_macro_f1']:.4f} | min_c={row['best_val_min_class_f1']:.4f} | "
                f"f1_ema={ema:.4f} | {cmp_str}"
            )
        return row

    def _print_stage_table(
        self, title: str, entries: List[tuple[str, str, dict]]
    ) -> None:
        base_ema = self._baseline_ema if self._baseline_ema is not None else 0.0
        ranked = sorted(
            entries, key=lambda x: float(x[2]["best_val_ema_balanced_f1"]), reverse=True
        )
        table_max_ema = (
            float(ranked[0][2]["best_val_ema_balanced_f1"]) if ranked else 0.0
        )
        global_max_ema = max(self._current_max_ema or 0.0, table_max_ema)

        self._log(f"\n--- {title} ---")
        self._log(
            f"{'Rank':<5} {'Family':<10} {'Architecture':<24} {'Params':>10} "
            f"{'Convs':>5} {'Out':>7} {'MACs(M)':>8} {'Val F1':>8} "
            f"{'Min-C':>7} {'f1_ema':>8} {'Δ Base':>8} {'Δ Max':>8} {'Ep(ms)':>7} {'BestEp':>6}"
        )
        for rank, (family, name, row) in enumerate(ranked, start=1):
            ema = float(row["best_val_ema_balanced_f1"])
            self._log(
                f"{rank:<5} {family:<10} {name:<24} {int(row['parameter_count']):>10,} "
                f"{int(row['num_conv_layers']):>5} {row['final_spatial_size']:>7} "
                f"{float(row['estimated_macs_m']):8.2f} "
                f"{float(row['best_val_macro_f1']):8.4f} "
                f"{float(row['best_val_min_class_f1']):7.4f} "
                f"{ema:8.4f} {ema - base_ema:+8.4f} {ema - global_max_ema:+8.4f} "
                f"{float(row['mean_epoch_ms']):7.1f} {int(row['best_epoch']):6d}"
            )

    def run(self) -> None:
        primary_seed = self.seeds[0]
        X_tr_p, _, X_va_p, _, _, _, _, _ = self._get_seed_arrays(
            primary_seed, include_test=False
        )
        eff_tpc = self._effective_train_per_class.get(
            primary_seed, int(X_tr_p.shape[0] // max(1, len(self._class_order)))
        )
        use_aug = self.aug_copies > 0 and self.aug_preset.strip().lower() != "none"
        eff_train_epoch = int(X_tr_p.shape[0]) * ((self.aug_copies + 1) if use_aug else 1)

        prep_sig = self._base_preprocess.config_signature()
        act_label = (
            self.conv_activation
            if self.conv_activation == self.head_activation
            else f"{self.conv_activation}+{self.head_activation}"
        )
        preset_names = [p.name for p in self._presets]
        self._baseline_name = (
            self.BASELINE_NAME
            if self.BASELINE_NAME in preset_names
            else preset_names[0]
        )

        self._log(
            f"=== NeuroLens CNN & Modern Architecture Benchmark Testbench ===\n"
            f"Architectures ({len(self._presets)}): {preset_names}\n"
            f"Reference baseline: {self._baseline_name} | CNN Activation: {act_label} | "
            f"Modern: native (gelu/relu6) | Conv bias: {self.use_conv_bias} | "
            f"Dropout: {self.dropout_rate} | DropPath: {self.drop_path_rate}\n"
            f"Data mode: {'ALL AVAILABLE DATA' if self.all_data else f'per_class={eff_tpc}'} "
            f"(base_train={int(X_tr_p.shape[0])}, val={int(X_va_p.shape[0])}, "
            f"aug_copies={self.aug_copies} -> {eff_train_epoch} samples/epoch)\n"
            f"Primary seed: {primary_seed} | Verification seeds: {self.seeds} | "
            f"Verify top-K: {min(self.verify_top_k, len(self._presets))}\n"
            f"Metrics CSV: {self.output_csv} | Stats CSV: {self.stats_csv}"
        )

        self._log("\n=== Stage 1: Architecture Screening (1_architectures) ===")
        stage1_entries: List[tuple[str, str, dict]] = []
        leaderboard: List[tuple[float, str, ArchExperimentSpec]] = []
        baseline_spec: ArchExperimentSpec | None = None

        for preset in self._presets:
            spec = self._make_experiment_spec(
                preset, stage="1_architectures", seed=primary_seed, prep_sig=prep_sig
            )
            try:
                row = self._run_or_reuse_spec(spec, include_test=False)
            except Exception as exc:
                self._log(f"  [FAILED] {spec.stage}/{spec.name}: {exc!r}")
                tf.keras.backend.clear_session()
                gc.collect()
                if preset.name == self._baseline_name:
                    raise
                continue
            ema = float(row["best_val_ema_balanced_f1"])
            stage1_entries.append((preset.family, preset.name, row))
            leaderboard.append((ema, preset.name, spec))
            if preset.name == self._baseline_name:
                baseline_spec = spec

        assert baseline_spec is not None
        self._print_stage_table(
            f"Stage 1 Architecture Leaderboard (seed={primary_seed})", stage1_entries
        )

        unique_finalists: List[tuple[str, ArchExperimentSpec]] = [
            (baseline_spec.name, baseline_spec)
        ]
        seen_final_sigs = {baseline_spec.config_signature()}
        target_k = min(self.verify_top_k, len(leaderboard))

        for _, label, spec in sorted(leaderboard, key=lambda x: x[0], reverse=True):
            if len(unique_finalists) >= target_k:
                break
            sig = spec.config_signature()
            if sig not in seen_final_sigs:
                seen_final_sigs.add(sig)
                unique_finalists.append((label, spec))

        self._log(
            f"\n=== Stage 2: Multi-Seed Held-Out Test Verification "
            f"({len(unique_finalists)} architectures x {len(self.seeds)} seeds) ==="
        )
        verify_rows: dict[tuple[str, int], dict] = {}
        for label, proto_spec in unique_finalists:
            for s in self.seeds:
                verify_spec = replace(proto_spec, stage="2_verify", name=label, seed=s)
                try:
                    verify_rows[(label, int(s))] = self._run_or_reuse_spec(
                        verify_spec, include_test=True
                    )
                except Exception as exc:
                    self._log(
                        f"  [FAILED] {verify_spec.stage}/{verify_spec.name} (s={s}): {exc!r}"
                    )
                    tf.keras.backend.clear_session()
                    gc.collect()

        self.run_statistical_analysis(unique_finalists, verify_rows=verify_rows)
        self._log(
            f"\n=== Architecture Testbench Complete in {self._suite_elapsed_str()} ==="
        )

    def run_statistical_analysis(
        self,
        finalists: List[tuple[str, ArchExperimentSpec]],
        verify_rows: dict[tuple[str, int], dict] | None = None,
    ) -> None:
        if len(self.seeds) < 2:
            self._log("[STATS] Need >= 2 seeds for paired hypothesis tests.")
            return

        if verify_rows is not None:
            by_name_seed = dict(verify_rows)
        else:
            by_name_seed = {
                (row["experiment_name"], int(row["seed"])): row
                for row in self._completed_runs.values()
                if row["stage"] == "2_verify"
            }

        base_name = finalists[0][0]
        if not all((base_name, s) in by_name_seed for s in self.seeds):
            self._log(f"[STATS] Missing baseline '{base_name}' across all seeds; skipping.")
            return

        base_f1 = np.array(
            [float(by_name_seed[(base_name, s)]["test_macro_f1"]) for s in self.seeds]
        )

        stat_fields = [
            "config_name",
            "arch_family",
            "parameter_count",
            "num_conv_layers",
            "estimated_macs_m",
            "n_seeds",
            "test_f1_mean",
            "test_f1_std",
            "test_min_class_f1_mean",
            "test_class_f1_spread_mean",
            "delta_f1_vs_baseline",
            "delta_f1_vs_max",
            "ci95_low",
            "ci95_high",
            "paired_t_pval",
            "wilcoxon_pval",
            "test_mcc_mean",
            "test_mcc_std",
            "mean_train_time_s",
            "mean_inf_ms_per_img",
        ]
        t_crit_table = {
            2: 12.706,
            3: 4.303,
            4: 3.182,
            5: 2.776,
            6: 2.571,
            7: 2.447,
            8: 2.365,
            9: 2.306,
            10: 2.262,
        }
        stat_rows: List[dict] = []

        for label, proto_spec in finalists:
            if not all((label, s) in by_name_seed for s in self.seeds):
                self._log(f"[STATS] Skipping '{label}': incomplete seeds.")
                continue

            rows_s = [by_name_seed[(label, s)] for s in self.seeds]
            f1_arr = np.array([float(r["test_macro_f1"]) for r in rows_s])
            min_c_arr = np.array([float(r["test_min_class_f1"]) for r in rows_s])
            spread_arr = np.array([float(r["test_f1_std"]) for r in rows_s])
            mcc_arr = np.array([float(r["test_mcc"]) for r in rows_s])
            time_arr = np.array([float(r["train_time_s"]) for r in rows_s])
            inf_arr = np.array([float(r["inference_time_ms_per_img"]) for r in rows_s])

            diffs = f1_arr - base_f1
            mean_diff = float(np.mean(diffs))
            n = len(self.seeds)

            if label == base_name or np.allclose(diffs, 0.0):
                t_pval, w_pval, ci_lo, ci_hi = 1.0, 1.0, 0.0, 0.0
            else:
                se = float(np.std(diffs, ddof=1)) / math.sqrt(n)
                if stats is not None:
                    t_res = stats.ttest_rel(f1_arr, base_f1)
                    t_pval = float(t_res.pvalue) if math.isfinite(t_res.pvalue) else 1.0
                    t_crit = float(stats.t.ppf(0.975, df=n - 1))
                    try:
                        w_pval = float(stats.wilcoxon(f1_arr, base_f1).pvalue)
                    except Exception:
                        w_pval = 1.0
                else:
                    t_stat = mean_diff / max(se, 1e-12)
                    t_pval = float(math.erfc(abs(t_stat) / math.sqrt(2.0)))
                    t_crit = t_crit_table.get(n, 1.96)
                    w_pval = t_pval
                ci_lo = mean_diff - t_crit * se
                ci_hi = mean_diff + t_crit * se

            stat_rows.append(
                {
                    "config_name": label,
                    "arch_family": proto_spec.family,
                    "parameter_count": int(rows_s[0]["parameter_count"]),
                    "num_conv_layers": proto_spec.num_conv_layers,
                    "estimated_macs_m": proto_spec.estimated_macs_m,
                    "n_seeds": n,
                    "test_f1_mean": round(float(np.mean(f1_arr)), 6),
                    "test_f1_std": round(float(np.std(f1_arr, ddof=1)), 6),
                    "test_min_class_f1_mean": round(float(np.mean(min_c_arr)), 6),
                    "test_class_f1_spread_mean": round(float(np.mean(spread_arr)), 6),
                    "delta_f1_vs_baseline": round(mean_diff, 6),
                    "delta_f1_vs_max": 0.0,
                    "ci95_low": round(ci_lo, 6),
                    "ci95_high": round(ci_hi, 6),
                    "paired_t_pval": round(t_pval, 6),
                    "wilcoxon_pval": round(w_pval, 6),
                    "test_mcc_mean": round(float(np.mean(mcc_arr)), 6),
                    "test_mcc_std": round(float(np.std(mcc_arr, ddof=1)), 6),
                    "mean_train_time_s": round(float(np.mean(time_arr)), 2),
                    "mean_inf_ms_per_img": round(float(np.mean(inf_arr)), 4),
                }
            )

        if not stat_rows:
            return

        max_mean_f1 = max(r["test_f1_mean"] for r in stat_rows)
        for r in stat_rows:
            r["delta_f1_vs_max"] = round(r["test_f1_mean"] - max_mean_f1, 6)

        self._log("\n=== Stage 2 Paired Statistical & 4-Class Balance Comparison ===")
        self._log(
            f"{'Architecture':<24} {'Params':>10} {'Test F1 (±SD)':>17} {'Δ Base':>8} "
            f"{'Δ Max':>8} {'p-val':>8} {'Min-C':>7} {'MCC':>7} {'Inf(ms)':>8}"
        )
        for row in stat_rows:
            f1_str = f"{row['test_f1_mean']:.4f}±{row['test_f1_std']:.4f}"
            self._log(
                f"{row['config_name']:<24} {row['parameter_count']:>10,} {f1_str:>17} "
                f"{row['delta_f1_vs_baseline']:+8.4f} {row['delta_f1_vs_max']:+8.4f} "
                f"{row['paired_t_pval']:8.4f} {row['test_min_class_f1_mean']:7.4f} "
                f"{row['test_mcc_mean']:7.4f} {row['mean_inf_ms_per_img']:8.3f}"
            )

        tmp_stats = self.stats_csv.with_suffix(".csv.tmp")
        with tmp_stats.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=stat_fields)
            writer.writeheader()
            writer.writerows(stat_rows)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_stats, self.stats_csv)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="NeuroLens CNN & Modern Architecture Benchmark Testbench"
    )
    parser.add_argument("--dataset", type=str, default="../data/images")
    parser.add_argument(
        "--output", type=str, default="results/testbench_architectures_metrics.csv"
    )
    parser.add_argument("--epoch-output", type=str, default=None)
    parser.add_argument("--stats-output", type=str, default=None)
    parser.add_argument(
        "--work-dir", type=str, default="results/testbench_architecture_runs"
    )
    parser.add_argument("--train-per-class", type=int, default=150)
    parser.add_argument("--val-total", type=int, default=1120)
    parser.add_argument(
        "--all-data",
        action="store_true",
        help="Use all available per-class training samples",
    )
    parser.add_argument("--crop-to-brain", action="store_true")
    parser.add_argument("--n4-bias", action="store_true")
    parser.add_argument("--foreground-zscore", action="store_true")
    parser.add_argument("--input-size", type=int, default=128)
    parser.add_argument("--aug-copies", type=int, default=2)
    parser.add_argument("--aug-preset", type=str, default="mri_full")
    parser.add_argument("--denoise", type=str, default="none")
    parser.add_argument("--intensity-norm", type=str, default="none")
    parser.add_argument("--contrast", type=str, default="none")
    parser.add_argument("--edge-filter", type=str, default="none")
    parser.add_argument("--feature-channels", type=str, default="none")
    parser.add_argument(
        "--activation",
        type=str,
        default="relu",
        help="Shared activation for classic CNN blocks and head (default: relu)",
    )
    parser.add_argument("--conv-activation", type=str, default=None)
    parser.add_argument("--head-activation", type=str, default=None)
    parser.add_argument(
        "--no-conv-bias",
        action="store_true",
        help="Disable Conv2D bias on classic CNNs when BatchNorm is enabled",
    )
    parser.add_argument(
        "--architectures",
        type=str,
        nargs="+",
        default=None,
        help="Subset of preset names to run (default: all 10)",
    )
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--dropout", type=float, default=0.25)
    parser.add_argument(
        "--drop-path-rate",
        type=float,
        default=0.1,
        help="Max stochastic depth rate for modern architectures (default: 0.1)",
    )
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--ema-alpha", type=float, default=0.4)
    parser.add_argument("--verify-top-k", type=int, default=4)
    parser.add_argument(
        "--verify-all",
        action="store_true",
        help="Verify all screened architectures across all seeds in Stage 2",
    )
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 100, 2026])
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument("--fresh", action="store_true")
    parser.add_argument("--mixed-precision", action="store_true")
    parser.add_argument("--xla", action="store_true")
    parser.add_argument("--verbose", type=int, default=1)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    conv_act = args.conv_activation or args.activation
    head_act = args.head_activation or args.activation
    verify_k = len(ARCHITECTURE_PRESETS) if args.verify_all else args.verify_top_k

    tb = ArchitectureTestbench(
        dataset_path=args.dataset,
        output_csv=args.output,
        epoch_csv=args.epoch_output,
        stats_csv=args.stats_output,
        work_dir=args.work_dir,
        train_per_class=args.train_per_class,
        val_total=args.val_total,
        all_data=args.all_data,
        input_size=args.input_size,
        aug_copies=args.aug_copies,
        aug_preset=args.aug_preset,
        crop_to_brain=args.crop_to_brain,
        n4_bias=args.n4_bias,
        denoise_method=args.denoise,
        intensity_norm=args.intensity_norm,
        contrast_method=args.contrast,
        edge_filter=args.edge_filter,
        feature_channels=args.feature_channels,
        foreground_zscore=args.foreground_zscore,
        conv_activation=conv_act,
        head_activation=head_act,
        use_conv_bias=not args.no_conv_bias,
        architectures=args.architectures,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.lr,
        weight_decay=args.weight_decay,
        dropout_rate=args.dropout,
        drop_path_rate=args.drop_path_rate,
        patience=args.patience,
        ema_alpha=args.ema_alpha,
        verify_top_k=verify_k,
        seeds=args.seeds,
        num_workers=args.workers,
        resume=not args.fresh,
        mixed_precision=args.mixed_precision,
        xla=args.xla,
        verbose=args.verbose,
    )
    tb.run()


if __name__ == "__main__":
    main()