from __future__ import annotations

import argparse
import csv
import gc
import inspect
import json
import math
import sys
import tempfile
from pathlib import Path
from typing import Callable, Dict, List, Sequence

_SRC_ROOT = str(Path(__file__).resolve().parents[1])
if _SRC_ROOT not in sys.path:
    sys.path.insert(0, _SRC_ROOT)

import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf

from neurolens.data_management.DatasetManager import DatasetManager
from neurolens.data_management.TumorClass import TumorClass
from neurolens.data_storage.ModelConfig import ModelConfig
from neurolens.evaluation.Testbench import ExperimentSpec, Testbench
from neurolens.network.CNNClassifier import ActivationSpecType, CNNClassifier

ALLOWED_ACTIVATIONS: tuple[str, ...] = (
    "swish",
    "leaky_relu",
    "relu6",
    "gelu",
    "elu",
    "vaf",
    "prppsg",
    "soft_clipping",
    "trainable_swish",
    "apl",
    "csinelu",
)

ALLOWED_ACTIVATION_SET = set(ALLOWED_ACTIVATIONS)

FAMILY_COLORS: Dict[str, str] = {
    "Baseline": "#4B5563",
    "Rectified": "#2563EB",
    "Exponential": "#0D9488",
    "SmoothGated": "#7C3AED",
    "Parametric": "#D97706",
    "CustomSine": "#DC2626",
    "Combo": "#059669",
}

CURVE_PALETTE: List[str] = [
    "#DC2626",
    "#2563EB",
    "#059669",
    "#7C3AED",
    "#D97706",
    "#0D9488",
    "#DB2777",
    "#4F46E5",
    "#65A30D",
    "#0891B2",
    "#4B5563",
]

TUMOR_CLASSES = ["glioma", "meningioma", "no_tumor", "pituitary"]
TUMOR_LABELS = ["Glioma", "Meningioma", "No Tumor", "Pituitary"]

_INT_COLS = {
    "run_id",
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
    "n_seeds",
    *(f"cm_{r}{c}" for r in range(4) for c in range(4)),
}

_STR_COLS = {
    "stage",
    "experiment_name",
    "activation_family",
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
    "config_name",
}


def _norm_act_name(value: object) -> str:
    norm = str(value or "").strip().lower().replace("-", "_")
    return "csinelu" if norm == "c_sinelu" else norm


def _is_allowed_experiment(row: dict) -> bool:
    conv = row.get("conv_activation")
    head = row.get("head_activation")
    if conv is not None and head is not None:
        return (
            _norm_act_name(conv) in ALLOWED_ACTIVATION_SET
            and _norm_act_name(head) in ALLOWED_ACTIVATION_SET
        )
    name = row.get("experiment_name") or row.get("config_name") or row.get("activation_name")
    if not name:
        return False
    parts = [_norm_act_name(p) for p in str(name).split("+") if p.strip()]
    return bool(parts) and all(p in ALLOWED_ACTIVATION_SET for p in parts)


def _is_unfiltered_row(row: dict) -> bool:
    for int_col in ("crop_to_brain", "n4_bias", "foreground_zscore"):
        val = row.get(int_col)
        if val is not None and int(val) != 0:
            return False
    for str_col in ("denoise_method", "edge_filter", "contrast_method", "intensity_norm"):
        val = row.get(str_col)
        if val is not None and str(val).strip().lower() not in ("", "none"):
            return False
    return True


def _filter_metrics_rows(rows: List[dict]) -> List[dict]:
    return [r for r in rows if _is_allowed_experiment(r) and _is_unfiltered_row(r)]


def _filter_epoch_rows(rows: List[dict], allowed_run_ids: set[int]) -> List[dict]:
    return [
        r
        for r in rows
        if _is_allowed_experiment(r)
        and _is_unfiltered_row(r)
        and (
            not allowed_run_ids
            or r.get("run_id") is None
            or r.get("run_id") in allowed_run_ids
        )
    ]


def _filter_stats_rows(rows: List[dict]) -> List[dict]:
    return [r for r in rows if _is_allowed_experiment(r)]


def _read_csv_rows(path: Path) -> List[dict]:
    if not path.exists() or path.stat().st_size == 0:
        return []
    rows: List[dict] = []
    with path.open("r", newline="", encoding="utf-8") as fh:
        for raw in csv.DictReader(fh):
            parsed: dict = {}
            for k, v in raw.items():
                if k is None:
                    continue
                if v is None or v == "":
                    parsed[k] = None
                elif k in _STR_COLS:
                    parsed[k] = str(v)
                elif k in _INT_COLS:
                    parsed[k] = int(float(v))
                else:
                    try:
                        fval = float(v)
                        parsed[k] = fval if math.isfinite(fval) else None
                    except ValueError:
                        parsed[k] = str(v)
            rows.append(parsed)
    return rows


def _configure_style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "#FAFAFA",
            "axes.edgecolor": "#D1D5DB",
            "axes.grid": True,
            "grid.color": "#E5E7EB",
            "grid.linestyle": "--",
            "grid.linewidth": 0.7,
            "font.size": 9.5,
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.5,
            "legend.frameon": True,
            "legend.facecolor": "white",
            "legend.edgecolor": "#E5E7EB",
        }
    )


def _save_fig(fig: plt.Figure, out_path: Path, dpi: int) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    print(f"[SAVED] {out_path}")


def plot_stage1_leaderboard(
    metrics_rows: List[dict], out_dir: Path, dpi: int
) -> None:
    filtered = _filter_metrics_rows(metrics_rows)
    s1 = [r for r in filtered if r.get("stage") == "1_activations"]
    if not s1:
        print("[SKIP] Stage 1 leaderboard: no unfiltered '1_activations' rows found.")
        return

    s1.sort(key=lambda r: float(r["best_val_ema_balanced_f1"]))
    ref_ema = float(np.median([float(r["best_val_ema_balanced_f1"]) for r in s1]))

    fig, (ax_main, ax_loss) = plt.subplots(
        1,
        2,
        figsize=(13.5, max(5.2, 0.45 * len(s1) + 1.6)),
        sharey=True,
        gridspec_kw={"width_ratios": [2.2, 1.0]},
    )

    y = np.arange(len(s1))
    ema_vals = [float(r["best_val_ema_balanced_f1"]) for r in s1]
    min_c_vals = [float(r["best_val_min_class_f1"]) for r in s1]
    loss_vals = [float(r["best_val_loss"]) for r in s1]
    colors = [FAMILY_COLORS.get(r["activation_family"], "#3B82F6") for r in s1]

    ax_main.barh(
        y,
        ema_vals,
        color=colors,
        height=0.66,
        alpha=0.92,
        edgecolor="#1F2937",
        linewidth=0.6,
        label="Val EMA Balanced F1",
    )
    ax_main.scatter(
        min_c_vals,
        y,
        color="#111827",
        marker="D",
        s=32,
        zorder=4,
        label="Min-Class Val F1",
    )
    ax_main.axvline(
        ref_ema,
        color="#DC2626",
        linestyle="--",
        linewidth=1.3,
        label=f"Median ({ref_ema:.4f})",
    )

    xmin = max(0.0, min(min_c_vals) - 0.05)
    xmax = min(1.03, max(ema_vals) + 0.065)
    ax_main.set_xlim(xmin, xmax)
    ax_main.set_yticks(y)
    ax_main.set_yticklabels(
        [f"{r['experiment_name']}  [{r['activation_family']}]" for r in s1]
    )
    ax_main.set_xlabel("Validation F1 Score")
    ax_main.set_title("Stage 1: Individual Activation Ranking (Primary Seed)")

    for idx, r in enumerate(s1):
        ema = float(r["best_val_ema_balanced_f1"])
        delta = ema - ref_ema
        norm_name = _norm_act_name(r["experiment_name"])
        ax_main.text(
            ema + 0.004,
            idx,
            f"{ema:.4f} ({delta:+.4f})",
            va="center",
            ha="left",
            fontsize=8.5,
            fontweight="bold" if norm_name in ("csinelu", "swish") else "normal",
        )

    seen_families: set[str] = set()
    handles, labels = ax_main.get_legend_handles_labels()
    for r in s1:
        fam = r["activation_family"]
        if fam not in seen_families:
            seen_families.add(fam)
            handles.append(
                plt.Rectangle((0, 0), 1, 1, color=FAMILY_COLORS.get(fam, "#3B82F6"))
            )
            labels.append(f"Family: {fam}")
    ax_main.legend(handles, labels, loc="lower right", fontsize=8)

    ax_loss.barh(
        y,
        loss_vals,
        color="#64748B",
        height=0.58,
        alpha=0.82,
        edgecolor="#1F2937",
        linewidth=0.5,
    )
    ax_loss.set_xlabel("Best Validation Cross-Entropy Loss")
    ax_loss.set_title("Best Val Loss (Convergence Epoch)")
    max_loss = max(max(loss_vals), 1e-6)
    ax_loss.set_xlim(0, max_loss * 1.24)
    for idx, r in enumerate(s1):
        vloss = float(r["best_val_loss"])
        ax_loss.text(
            vloss + max_loss * 0.02,
            idx,
            f"{vloss:.4f} (ep {int(r['best_epoch'])})",
            va="center",
            ha="left",
            fontsize=8.2,
        )

    fig.suptitle(
        "NeuroLens CNN — Stage 1 Activation Function Benchmark",
        fontsize=13,
        fontweight="bold",
        y=1.02,
    )
    _save_fig(fig, out_dir / "01_stage1_activations_leaderboard.png", dpi)


def plot_stage2_combo_heatmap(
    metrics_rows: List[dict], out_dir: Path, dpi: int
) -> None:
    filtered = _filter_metrics_rows(metrics_rows)
    s1 = [r for r in filtered if r.get("stage") == "1_activations"]
    s2 = [r for r in filtered if r.get("stage") == "2_combos"]
    if not s2:
        print("[SKIP] Stage 2 heatmap: no unfiltered '2_combos' rows found.")
        return

    pool = sorted(
        {r["conv_activation"] for r in s2} | {r["head_activation"] for r in s2},
        key=lambda x: (_norm_act_name(x) != "csinelu", _norm_act_name(x) != "swish", x),
    )

    combined = s1 + s2
    score_mat = np.full((len(pool), len(pool)), np.nan, dtype=float)
    for r_idx, conv_act in enumerate(pool):
        for c_idx, head_act in enumerate(pool):
            matches = [
                float(r["best_val_ema_balanced_f1"])
                for r in combined
                if r["conv_activation"] == conv_act and r["head_activation"] == head_act
            ]
            if matches:
                score_mat[r_idx, c_idx] = max(matches)

    valid_vals = score_mat[np.isfinite(score_mat)]
    if not len(valid_vals):
        print("[SKIP] Stage 2 heatmap: no valid combo scores found.")
        return

    ref_ema = float(np.nanmedian(score_mat))

    fig, (ax_hm, ax_top) = plt.subplots(
        1,
        2,
        figsize=(14.5, max(5.6, 0.72 * len(pool) + 2.0)),
        gridspec_kw={"width_ratios": [1.35, 1.0]},
    )

    vmin = float(valid_vals.min()) - 0.005
    vmax = float(valid_vals.max()) + 0.002

    im = ax_hm.imshow(score_mat, cmap="YlGnBu", vmin=vmin, vmax=vmax, aspect="auto")
    cbar = fig.colorbar(im, ax=ax_hm, fraction=0.046, pad=0.04)
    cbar.set_label("Val EMA Balanced F1")

    ax_hm.set_xticks(np.arange(len(pool)))
    ax_hm.set_yticks(np.arange(len(pool)))
    ax_hm.set_xticklabels(pool, rotation=30, ha="right")
    ax_hm.set_yticklabels(pool)
    ax_hm.set_xlabel("Classifier Head Activation")
    ax_hm.set_ylabel("Convolutional Backbone Activation")
    ax_hm.set_title("Conv × Head Cross-Activation Matrix (f1_ema & Δ median)")
    ax_hm.grid(False)

    mid_val = 0.5 * (vmin + vmax)
    for r in range(len(pool)):
        for c in range(len(pool)):
            val = score_mat[r, c]
            if np.isfinite(val):
                delta = val - ref_ema
                txt_color = "white" if val > mid_val else "#111827"
                ax_hm.text(
                    c,
                    r,
                    f"{val:.4f}\n({delta:+.4f})",
                    ha="center",
                    va="center",
                    fontsize=8.2,
                    fontweight="bold" if r == c or val >= vmax - 0.003 else "normal",
                    color=txt_color,
                )
            else:
                ax_hm.text(c, r, "—", ha="center", va="center", color="#9CA3AF")

    best_by_pair: Dict[tuple[str, str], dict] = {}
    for r in sorted(
        combined, key=lambda x: float(x["best_val_ema_balanced_f1"]), reverse=True
    ):
        pair = (r["conv_activation"], r["head_activation"])
        if pair not in best_by_pair:
            best_by_pair[pair] = r

    top_rows = list(best_by_pair.values())[:12][::-1]
    if top_rows:
        y_top = np.arange(len(top_rows))
        top_emas = [float(r["best_val_ema_balanced_f1"]) for r in top_rows]
        bar_colors = [
            "#DC2626"
            if "csinelu" in _norm_act_name(r["activation_name"])
            else "#059669"
            for r in top_rows
        ]
        ax_top.barh(
            y_top,
            top_emas,
            color=bar_colors,
            height=0.65,
            edgecolor="#1F2937",
            linewidth=0.6,
        )
        ax_top.axvline(ref_ema, color="#DC2626", linestyle="--", linewidth=1.2)
        ax_top.set_yticks(y_top)
        ax_top.set_yticklabels([r["activation_name"] for r in top_rows])
        ax_top.set_xlim(
            max(0.0, min(top_emas) - 0.025),
            min(1.02, max(top_emas) + 0.035),
        )
        ax_top.set_xlabel("Val EMA Balanced F1")
        ax_top.set_title("Top 12 Configurations (Stages 1 & 2)")
        for idx, r in enumerate(top_rows):
            ema = float(r["best_val_ema_balanced_f1"])
            ax_top.text(
                ema + 0.002,
                idx,
                f"{ema:.4f} ({ema - ref_ema:+.4f})",
                va="center",
                fontsize=8.3,
            )
    else:
        ax_top.axis("off")

    fig.suptitle(
        "NeuroLens CNN — Stage 2 Conv + Head Activation Combinations",
        fontsize=13,
        fontweight="bold",
        y=1.02,
    )
    _save_fig(fig, out_dir / "02_stage2_conv_head_heatmap.png", dpi)


def plot_efficiency_pareto(
    metrics_rows: List[dict], out_dir: Path, dpi: int
) -> None:
    filtered = _filter_metrics_rows(metrics_rows)
    dedup: Dict[tuple[str, str], dict] = {}
    for r in filtered:
        if r.get("stage") not in ("1_activations", "2_combos"):
            continue
        pair = (r["conv_activation"], r["head_activation"])
        if pair not in dedup or float(r["best_val_ema_balanced_f1"]) > float(
            dedup[pair]["best_val_ema_balanced_f1"]
        ):
            dedup[pair] = r

    sub = list(dedup.values())
    if not sub:
        print("[SKIP] Efficiency Pareto: no unfiltered Stage 1/2 rows found.")
        return

    base_params = min(int(r["parameter_count"]) for r in sub)
    for r in sub:
        r["_extra_params"] = int(r["parameter_count"]) - base_params

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.5))

    by_fam: Dict[str, List[dict]] = {}
    for r in sub:
        by_fam.setdefault(r["activation_family"], []).append(r)

    for fam, grp in by_fam.items():
        ax1.scatter(
            [float(r["mean_epoch_ms"]) for r in grp],
            [float(r["best_val_ema_balanced_f1"]) for r in grp],
            s=75,
            color=FAMILY_COLORS.get(fam, "#3B82F6"),
            edgecolors="#111827",
            linewidth=0.7,
            alpha=0.9,
            label=fam,
            zorder=3,
        )

    ordered = sorted(sub, key=lambda r: float(r["mean_epoch_ms"]))
    pareto_pts = []
    best_so_far = -1.0
    for r in ordered:
        ema = float(r["best_val_ema_balanced_f1"])
        if ema > best_so_far:
            best_so_far = ema
            pareto_pts.append((float(r["mean_epoch_ms"]), ema))
    if len(pareto_pts) >= 2:
        px, py = zip(*pareto_pts)
        ax1.plot(
            px, py, color="#111827", linestyle=":", linewidth=1.3, label="Pareto Frontier"
        )

    top_sorted = sorted(
        sub, key=lambda r: float(r["best_val_ema_balanced_f1"]), reverse=True
    )
    top_names = {_norm_act_name(r["activation_name"]) for r in top_sorted[:6]} | {
        "csinelu",
        "swish",
        "trainable_swish",
        "vaf",
    }
    for r in sub:
        norm_name = _norm_act_name(r["activation_name"])
        if norm_name in top_names:
            ax1.annotate(
                r["activation_name"],
                (float(r["mean_epoch_ms"]), float(r["best_val_ema_balanced_f1"])),
                textcoords="offset points",
                xytext=(5, 4),
                fontsize=8,
                fontweight="bold" if "csinelu" in norm_name else "normal",
            )

    ax1.set_xlabel("Mean Epoch Duration (ms)")
    ax1.set_ylabel("Val EMA Balanced F1")
    ax1.set_title("Compute Latency vs. Validation F1")
    ax1.legend(loc="lower right", fontsize=8)

    s1 = sorted(
        [r for r in sub if r.get("stage") == "1_activations"],
        key=lambda r: float(r["mean_epoch_ms"]),
    )
    if s1:
        y = np.arange(len(s1))
        ep_ms_vals = [float(r["mean_epoch_ms"]) for r in s1]
        colors = [FAMILY_COLORS.get(r["activation_family"], "#3B82F6") for r in s1]
        ax2.barh(
            y,
            ep_ms_vals,
            color=colors,
            height=0.64,
            edgecolor="#1F2937",
            linewidth=0.5,
        )
        ax2.set_yticks(y)
        ax2.set_yticklabels([r["experiment_name"] for r in s1])
        ax2.set_xlabel("Mean Epoch Time (ms)")
        ax2.set_title("Stage 1 Epoch Runtime & Extra Trainable Params")
        xmax = max(max(ep_ms_vals), 1e-6)
        ax2.set_xlim(0, xmax * 1.28)
        for idx, r in enumerate(s1):
            extra = int(r["_extra_params"])
            param_note = f" (+{extra}p)" if extra > 0 else ""
            ms = float(r["mean_epoch_ms"])
            ax2.text(
                ms + xmax * 0.015,
                idx,
                f"{ms:.1f} ms{param_note}",
                va="center",
                fontsize=8.2,
            )

    fig.suptitle(
        "NeuroLens CNN — Computational Efficiency & Parameter Cost",
        fontsize=13,
        fontweight="bold",
        y=1.02,
    )
    _save_fig(fig, out_dir / "03_efficiency_pareto_frontier.png", dpi)


def plot_training_curves(
    epoch_rows: List[dict], metrics_rows: List[dict], out_dir: Path, dpi: int
) -> None:
    filtered_metrics = _filter_metrics_rows(metrics_rows)
    allowed_run_ids = {
        r["run_id"] for r in filtered_metrics if r.get("run_id") is not None
    }
    filtered_epochs = _filter_epoch_rows(epoch_rows, allowed_run_ids)
    if not filtered_epochs:
        print("[SKIP] Training curves: epoch CSV is empty or missing.")
        return

    s1_ep = [r for r in filtered_epochs if r.get("stage") == "1_activations"]
    if not s1_ep:
        print("[SKIP] Training curves: no unfiltered '1_activations' epoch rows found.")
        return

    available_by_norm: Dict[str, str] = {}
    for r in s1_ep:
        raw_name = str(r["experiment_name"])
        available_by_norm.setdefault(_norm_act_name(raw_name), raw_name)

    s1_met = sorted(
        [r for r in filtered_metrics if r.get("stage") == "1_activations"],
        key=lambda r: float(r["best_val_ema_balanced_f1"]),
        reverse=True,
    )

    selected: List[str] = []
    for must_have in ("csinelu", "swish"):
        if must_have in available_by_norm and available_by_norm[must_have] not in selected:
            selected.append(available_by_norm[must_have])
    for r in s1_met:
        norm_name = _norm_act_name(r["experiment_name"])
        if norm_name in available_by_norm:
            actual = available_by_norm[norm_name]
            if actual not in selected:
                selected.append(actual)
        if len(selected) >= len(ALLOWED_ACTIVATIONS):
            break
    for actual in sorted(available_by_norm.values()):
        if actual not in selected:
            selected.append(actual)
        if len(selected) >= len(ALLOWED_ACTIVATIONS):
            break

    if not selected:
        return

    fig, axes = plt.subplots(2, 2, figsize=(13.5, 8.8), sharex=True)
    ax_tl, ax_vl, ax_ema, ax_minc = axes.flat

    for idx, name in enumerate(selected):
        rows_act = sorted(
            [r for r in s1_ep if r["experiment_name"] == name],
            key=lambda r: int(r["epoch"]),
        )
        epochs = [int(r["epoch"]) for r in rows_act]
        tr_loss = [float(r["train_loss"]) for r in rows_act]
        val_loss = [float(r["val_loss"]) for r in rows_act]
        val_ema = [float(r["val_ema_balanced_f1"]) for r in rows_act]
        val_minc = [float(r["val_min_class_f1"]) for r in rows_act]

        norm_name = _norm_act_name(name)
        color = CURVE_PALETTE[idx % len(CURVE_PALETTE)]
        lw = 2.3 if norm_name in ("csinelu", "swish") else 1.5
        ls = "--" if norm_name == "swish" else "-"

        ax_tl.plot(epochs, tr_loss, color=color, lw=lw, ls=ls, label=name)
        ax_vl.plot(epochs, val_loss, color=color, lw=lw, ls=ls, label=name)
        ax_ema.plot(epochs, val_ema, color=color, lw=lw, ls=ls, label=name)
        ax_minc.plot(epochs, val_minc, color=color, lw=lw, ls=ls, label=name)

        best_rows = [r for r in rows_act if int(r.get("is_best_epoch", 0)) == 1]
        if best_rows:
            b = best_rows[-1]
            ax_ema.scatter(
                [int(b["epoch"])],
                [float(b["val_ema_balanced_f1"])],
                color=color,
                marker="*",
                s=85,
                zorder=5,
            )
            ax_vl.scatter(
                [int(b["epoch"])],
                [float(b["val_loss"])],
                color=color,
                marker="*",
                s=85,
                zorder=5,
            )

    ax_tl.set_title("Training Loss")
    ax_tl.set_ylabel("Cross-Entropy Loss")
    ax_vl.set_title("Validation Loss (★ = Saved Checkpoint)")
    ax_vl.set_ylabel("Cross-Entropy Loss")
    ax_ema.set_title("Validation EMA Balanced F1 (Selection Metric)")
    ax_ema.set_ylabel("f1_ema")
    ax_ema.set_xlabel("Epoch")
    ax_minc.set_title("Worst-Class Validation F1 (4-Class Balance)")
    ax_minc.set_ylabel("Min-Class F1")
    ax_minc.set_xlabel("Epoch")

    ax_ema.legend(loc="lower right", ncol=3, fontsize=7.8)
    fig.suptitle(
        "NeuroLens CNN — Stage 1 Training & Convergence Dynamics",
        fontsize=13,
        fontweight="bold",
        y=1.01,
    )
    _save_fig(fig, out_dir / "04_training_dynamics_curves.png", dpi)


def plot_stage3_verification(
    metrics_rows: List[dict], stats_rows: List[dict], out_dir: Path, dpi: int
) -> None:
    filtered = _filter_metrics_rows(metrics_rows)
    filtered_stats = _filter_stats_rows(stats_rows)
    s3 = [r for r in filtered if r.get("stage") == "3_verify"]
    if not s3:
        print("[SKIP] Stage 3 verification: no unfiltered '3_verify' rows found.")
        return

    grouped: Dict[str, List[dict]] = {}
    for r in s3:
        grouped.setdefault(r["experiment_name"], []).append(r)

    agg: List[dict] = []
    for name, rows in grouped.items():
        f1s = np.array([float(r["test_macro_f1"]) for r in rows], dtype=float)
        min_cs = np.array([float(r["test_min_class_f1"]) for r in rows], dtype=float)
        mccs = np.array([float(r["test_mcc"]) for r in rows], dtype=float)
        agg.append(
            {
                "experiment_name": name,
                "test_f1_mean": float(np.mean(f1s)),
                "test_f1_std": float(np.std(f1s, ddof=1)) if len(f1s) > 1 else 0.0,
                "test_min_c_mean": float(np.mean(min_cs)),
                "test_mcc_mean": float(np.mean(mccs)),
                "seed_f1s": f1s,
            }
        )

    agg.sort(key=lambda r: r["test_f1_mean"], reverse=True)

    fig, (ax_bar, ax_ci) = plt.subplots(
        1,
        2,
        figsize=(13.8, max(4.6, 0.95 * len(agg) + 1.8)),
        gridspec_kw={"width_ratios": [1.3, 1.0]},
    )

    y = np.arange(len(agg))
    colors = [
        "#DC2626" if "csinelu" in _norm_act_name(r["experiment_name"]) else "#2563EB"
        for r in agg
    ]

    ax_bar.barh(
        y,
        [r["test_f1_mean"] for r in agg],
        xerr=[r["test_f1_std"] for r in agg],
        color=colors,
        height=0.56,
        alpha=0.9,
        capsize=4,
        edgecolor="#111827",
        linewidth=0.7,
        label="Mean Test Macro F1 (±SD)",
    )
    ax_bar.scatter(
        [r["test_min_c_mean"] for r in agg],
        y,
        color="#111827",
        marker="D",
        s=38,
        zorder=4,
        label="Mean Min-Class Test F1",
    )

    rng = np.random.default_rng(42)
    for idx, r in enumerate(agg):
        seed_vals = r["seed_f1s"]
        jitter = rng.uniform(-0.12, 0.12, size=len(seed_vals))
        ax_bar.scatter(
            seed_vals,
            np.full_like(seed_vals, idx, dtype=float) + jitter,
            color="white",
            edgecolors="#111827",
            s=28,
            zorder=5,
            label="Individual Seed" if idx == 0 else "",
        )

    xmin = max(0.0, min(float(r["test_min_class_f1"]) for r in s3) - 0.05)
    xmax = min(1.03, max(float(r["test_macro_f1"]) for r in s3) + 0.06)
    ax_bar.set_xlim(xmin, xmax)
    ax_bar.set_yticks(y)
    ax_bar.set_yticklabels([r["experiment_name"] for r in agg], fontweight="bold")
    ax_bar.invert_yaxis()
    ax_bar.set_xlabel("Held-Out Test Set Score")
    ax_bar.set_title("Multi-Seed Held-Out Test F1 (Mean ± SD & Seeds)")
    ax_bar.legend(loc="lower right", fontsize=8)

    for idx, r in enumerate(agg):
        ax_bar.text(
            r["test_f1_mean"] + r["test_f1_std"] + 0.005,
            idx,
            f"{r['test_f1_mean']:.4f}±{r['test_f1_std']:.4f}\n(MCC={r['test_mcc_mean']:.3f})",
            va="center",
            fontsize=8.2,
        )

    stats_by_name = {r["config_name"]: r for r in filtered_stats}
    matched_stats = [
        stats_by_name[r["experiment_name"]]
        for r in agg
        if r["experiment_name"] in stats_by_name
    ]

    if len(matched_stats) == len(agg) and matched_stats:
        ax_ci.axvline(0.0, color="#DC2626", linestyle="--", linewidth=1.2)
        lows = [float(st["ci95_low"]) for st in matched_stats]
        highs = [float(st["ci95_high"]) for st in matched_stats]
        for idx, st in enumerate(matched_stats):
            delta = float(st["delta_f1_vs_baseline"])
            lo = float(st["ci95_low"])
            hi = float(st["ci95_high"])
            pval = float(st["paired_t_pval"])
            is_ref = delta == 0.0 and lo == 0.0 and hi == 0.0
            c = "#4B5563" if is_ref else ("#059669" if delta > 0 else "#D97706")
            ax_ci.errorbar(
                delta,
                idx,
                xerr=[[max(0.0, delta - lo)], [max(0.0, hi - delta)]],
                fmt="o",
                color=c,
                ecolor=c,
                elinewidth=2.0,
                capsize=4,
                markersize=7,
            )
            lbl = (
                "Reference"
                if is_ref
                else f"Δ={delta:+.4f} [{lo:+.4f}, {hi:+.4f}] (p={pval:.3f})"
            )
            ax_ci.text(hi + 0.003, idx, lbl, va="center", fontsize=8.2)

        pad = max(0.02, max(h - l for l, h in zip(lows, highs)) * 0.65)
        ax_ci.set_xlim(min(lows) - 0.015, max(highs) + pad)
        ax_ci.set_yticks(y)
        ax_ci.set_yticklabels([st["config_name"] for st in matched_stats])
        ax_ci.invert_yaxis()
        ax_ci.set_xlabel("Paired Δ Test Macro F1 vs. Reference (95% CI)")
        ax_ci.set_title("Statistical Gain vs. Reference (Paired t-Test)")
    else:
        ax_ci.axis("off")

    fig.suptitle(
        "NeuroLens CNN — Stage 3 Held-Out Test Set Statistical Verification",
        fontsize=13,
        fontweight="bold",
        y=1.02,
    )
    _save_fig(fig, out_dir / "05_stage3_multiseed_verification.png", dpi)


def plot_per_class_and_cm(
    metrics_rows: List[dict], out_dir: Path, dpi: int
) -> None:
    filtered = _filter_metrics_rows(metrics_rows)
    s3 = [r for r in filtered if r.get("stage") == "3_verify"]
    if not s3:
        return

    configs = list(dict.fromkeys(r["experiment_name"] for r in s3))
    n_cfg = len(configs)

    fig = plt.figure(figsize=(3.8 * n_cfg + 4.5, 4.8))
    gs = fig.add_gridspec(1, n_cfg + 1, width_ratios=[1.55] + [1.0] * n_cfg, wspace=0.28)

    ax_cls = fig.add_subplot(gs[0, 0])
    x = np.arange(len(TUMOR_CLASSES))
    width = 0.8 / max(1, n_cfg)

    for idx, cfg in enumerate(configs):
        sub = [r for r in s3 if r["experiment_name"] == cfg]
        means = [float(np.mean([float(r[f"{c}_f1"]) for r in sub])) for c in TUMOR_CLASSES]
        stds = [
            float(np.std([float(r[f"{c}_f1"]) for r in sub], ddof=1)) if len(sub) > 1 else 0.0
            for c in TUMOR_CLASSES
        ]
        offset = (idx - (n_cfg - 1) / 2.0) * width
        ax_cls.bar(
            x + offset,
            means,
            width=width * 0.92,
            yerr=stds,
            capsize=2.5,
            color=CURVE_PALETTE[idx % len(CURVE_PALETTE)],
            edgecolor="#111827",
            linewidth=0.5,
            label=cfg,
        )

    ax_cls.set_xticks(x)
    ax_cls.set_xticklabels(TUMOR_LABELS, rotation=15)
    min_f1 = min(float(r[f"{c}_f1"]) for r in s3 for c in TUMOR_CLASSES)
    ax_cls.set_ylim(max(0.0, min_f1 - 0.08), 1.02)
    ax_cls.set_ylabel("Test F1 Score")
    ax_cls.set_title("Per-Class Test F1 (±SD)")
    ax_cls.legend(loc="lower right", fontsize=8)

    for idx, cfg in enumerate(configs):
        ax_cm = fig.add_subplot(gs[0, idx + 1])
        sub = [r for r in s3 if r["experiment_name"] == cfg]
        cm = np.zeros((4, 4), dtype=float)
        for r_i in range(4):
            for c_i in range(4):
                cm[r_i, c_i] = sum(float(row[f"cm_{r_i}{c_i}"]) for row in sub)
        row_sums = cm.sum(axis=1, keepdims=True)
        cm_norm = np.divide(cm, row_sums, out=np.zeros_like(cm), where=row_sums > 0)

        ax_cm.imshow(cm_norm, cmap="Blues", vmin=0.0, vmax=1.0)
        ax_cm.set_xticks(range(4))
        ax_cm.set_yticks(range(4))
        ax_cm.set_xticklabels(["Gl", "Me", "NT", "Pi"], fontsize=8.5)
        ax_cm.set_yticklabels(["Gl", "Me", "NT", "Pi"] if idx == 0 else [], fontsize=8.5)
        ax_cm.set_xlabel("Predicted")
        if idx == 0:
            ax_cm.set_ylabel("True Class")
        ax_cm.set_title(f"{cfg}\n(Aggregated CM)")
        ax_cm.grid(False)

        for r_i in range(4):
            for c_i in range(4):
                pct = cm_norm[r_i, c_i] * 100.0
                cnt = int(cm[r_i, c_i])
                ax_cm.text(
                    c_i,
                    r_i,
                    f"{pct:.1f}%\n({cnt})",
                    ha="center",
                    va="center",
                    fontsize=7.5,
                    color="white" if cm_norm[r_i, c_i] > 0.55 else "#111827",
                )

    fig.suptitle(
        "NeuroLens CNN — Stage 3 Per-Tumor-Class Performance & Confusion Matrices",
        fontsize=13,
        fontweight="bold",
        y=1.03,
    )
    _save_fig(fig, out_dir / "06_per_class_and_confusion_matrices.png", dpi)


def _load_saved_model(
    run_dir: Path,
    activation_arg: ActivationSpecType,
    dropout_rate: float = 0.25,
) -> tuple[CNNClassifier, ModelConfig, int]:
    conf_path = run_dir / "model.json"
    weights_path = run_dir / "model.weights.h5"
    if not conf_path.exists() or not weights_path.exists():
        raise FileNotFoundError(f"Missing checkpoint files in {run_dir}")

    raw = json.loads(conf_path.read_text(encoding="utf-8"))
    in_channels = int(raw.pop("inChannels", 1))
    raw.pop("convActivation", None)
    raw.pop("headActivation", None)

    cfg = ModelConfig(**raw)
    model = CNNClassifier(cfg, dropoutRate=dropout_rate, activation=activation_arg)
    dummy = tf.zeros((1, cfg.inputHeight, cfg.inputWidth, in_channels), dtype=tf.float32)
    model(dummy, training=False)
    model.load_weights(str(weights_path))
    return model, cfg, in_channels


def _collect_leaf_layers(root: tf.keras.Model) -> List[tf.keras.layers.Layer]:
    seen: set[int] = set()
    all_layers: List[tf.keras.layers.Layer] = []

    def _visit(obj) -> None:
        if isinstance(obj, tf.keras.layers.Layer):
            if id(obj) in seen:
                return
            seen.add(id(obj))
            if obj is not root:
                all_layers.append(obj)
            for sub in getattr(obj, "submodules", []):
                _visit(sub)
            for val in vars(obj).values():
                if isinstance(val, (list, tuple)):
                    for item in val:
                        _visit(item)

    _visit(root)

    leaf_layers: List[tf.keras.layers.Layer] = []
    for lyr in all_layers:
        has_child = any(
            sub is not lyr and isinstance(sub, tf.keras.layers.Layer)
            for sub in getattr(lyr, "submodules", [])
        )
        if not has_child:
            leaf_layers.append(lyr)
    return leaf_layers


def _classify_layer_op(layer_obj: tf.keras.layers.Layer) -> str:
    if isinstance(layer_obj, tf.keras.layers.Conv2D):
        return "Conv2D"
    if isinstance(
        layer_obj,
        (
            tf.keras.layers.BatchNormalization,
            tf.keras.layers.LayerNormalization,
            tf.keras.layers.GroupNormalization,
        ),
    ):
        return "BatchNorm"
    if isinstance(
        layer_obj,
        (tf.keras.layers.MaxPooling2D, tf.keras.layers.AveragePooling2D),
    ):
        return "MaxPool"
    return f"Act ({layer_obj.__class__.__name__})"


def _extract_full_pipeline_trace(
    model: CNNClassifier, x_batch: tf.Tensor
) -> tuple[List[tuple[int, str, np.ndarray]], List[tuple[int, str, np.ndarray]], np.ndarray]:
    leaf_layers = _collect_leaf_layers(model)
    raw_trace: List[tuple[str, bool, np.ndarray]] = []
    orig_layer_calls: Dict[int, Callable] = {}
    orig_tf_nn: Dict[str, Callable] = {}
    orig_keras_act: Dict[str, Callable] = {}
    in_hook = False

    ignored_types = (
        tf.keras.layers.Dropout,
        tf.keras.layers.SpatialDropout2D,
        tf.keras.layers.GlobalAveragePooling2D,
        tf.keras.layers.GlobalMaxPooling2D,
        tf.keras.layers.Flatten,
        tf.keras.layers.Reshape,
    )

    def _record_tensor(op_label: str, is_conv: bool, out) -> None:
        if (
            isinstance(out, tf.Tensor)
            and out.ndim == 4
            and out.shape[1] is not None
            and out.shape[2] is not None
            and int(out.shape[1]) > 1
            and int(out.shape[2]) > 1
        ):
            raw_trace.append((op_label, is_conv, out.numpy()[0]))

    def _wrap_layer(layer_obj: tf.keras.layers.Layer, fn: Callable) -> Callable:
        is_conv = isinstance(layer_obj, tf.keras.layers.Conv2D)
        is_ignored = isinstance(layer_obj, ignored_types)
        op_label = _classify_layer_op(layer_obj)

        def _wrapped(*args, **kwargs):
            nonlocal in_hook
            if in_hook or is_ignored:
                return fn(*args, **kwargs)
            in_hook = True
            try:
                out = fn(*args, **kwargs)
            finally:
                in_hook = False
            _record_tensor(op_label, is_conv, out)
            return out

        return _wrapped

    for layer in leaf_layers:
        orig_layer_calls[id(layer)] = layer.call
        layer.call = _wrap_layer(layer, layer.call)

    fn_names = [
        "relu",
        "leaky_relu",
        "relu6",
        "elu",
        "selu",
        "gelu",
        "silu",
        "swish",
        "mish",
        "hard_swish",
        "softplus",
        "tanh",
    ]
    for fname in fn_names:
        if hasattr(tf.nn, fname):
            orig_fn = getattr(tf.nn, fname)
            orig_tf_nn[fname] = orig_fn

            def _make_nn_wrapper(n: str, f: Callable) -> Callable:
                def _wrapped_nn(*args, **kwargs):
                    nonlocal in_hook
                    if in_hook:
                        return f(*args, **kwargs)
                    in_hook = True
                    try:
                        out = f(*args, **kwargs)
                    finally:
                        in_hook = False
                    _record_tensor(f"Act ({n})", False, out)
                    return out

                return _wrapped_nn

            setattr(tf.nn, fname, _make_nn_wrapper(fname, orig_fn))

        if hasattr(tf.keras.activations, fname):
            orig_kfn = getattr(tf.keras.activations, fname)
            orig_keras_act[fname] = orig_kfn

            def _make_k_wrapper(n: str, f: Callable) -> Callable:
                def _wrapped_k(*args, **kwargs):
                    nonlocal in_hook
                    if in_hook:
                        return f(*args, **kwargs)
                    in_hook = True
                    try:
                        out = f(*args, **kwargs)
                    finally:
                        in_hook = False
                    _record_tensor(f"Act ({n})", False, out)
                    return out

                return _wrapped_k

            setattr(tf.keras.activations, fname, _make_k_wrapper(fname, orig_kfn))

    try:
        logits = model(x_batch, training=False)
        probs = tf.nn.softmax(logits, axis=-1).numpy()[0]
    finally:
        for layer in leaf_layers:
            if id(layer) in orig_layer_calls:
                layer.call = orig_layer_calls[id(layer)]
        for fname, orig_fn in orig_tf_nn.items():
            setattr(tf.nn, fname, orig_fn)
        for fname, orig_kfn in orig_keras_act.items():
            setattr(tf.keras.activations, fname, orig_kfn)

    full_steps: List[tuple[int, str, np.ndarray]] = []
    block_idx = 0
    for op_label, is_conv, fmap in raw_trace:
        if is_conv:
            block_idx += 1
        b_num = max(1, block_idx)
        full_steps.append((b_num, f"B{b_num}: {op_label}", fmap))

    block_posts: List[tuple[int, str, np.ndarray]] = []
    for b_num in range(1, block_idx + 1):
        b_steps = [
            (lbl, fm)
            for bn, lbl, fm in full_steps
            if bn == b_num and "MaxPool" not in lbl
        ]
        if not b_steps:
            b_steps = [(lbl, fm) for bn, lbl, fm in full_steps if bn == b_num]
        if b_steps:
            chosen_lbl, chosen_fm = b_steps[-1]
            block_posts.append((b_num, chosen_lbl, chosen_fm))

    return full_steps, block_posts, probs


def _collapse_feature_map(fmap: np.ndarray, mode: str) -> np.ndarray:
    H, W, C = fmap.shape
    if mode == "max":
        img = np.max(fmap, axis=-1)
    elif mode == "top_channel":
        variances = np.var(fmap.reshape(-1, C), axis=0)
        img = fmap[..., int(np.argmax(variances))]
    elif mode == "grid2x2":
        variances = np.var(fmap.reshape(-1, C), axis=0)
        top_c = np.argsort(variances)[::-1][:4]
        tiles = []
        for idx in range(4):
            ch = fmap[..., top_c[idx]] if idx < len(top_c) else np.zeros((H, W))
            c_min, c_max = float(ch.min()), float(ch.max())
            tiles.append((ch - c_min) / (c_max - c_min + 1e-8))
        return np.concatenate(
            [
                np.concatenate([tiles[0], tiles[1]], axis=1),
                np.concatenate([tiles[2], tiles[3]], axis=1),
            ],
            axis=0,
        )
    else:
        img = np.mean(fmap, axis=-1)

    lo, hi = float(np.percentile(img, 1)), float(np.percentile(img, 99.5))
    if hi - lo < 1e-8:
        lo, hi = float(img.min()), float(img.max())
    return np.clip((img - lo) / (hi - lo + 1e-8), 0.0, 1.0)


def _load_direct_disk_sample(
    dataset_path: str,
    input_size: int,
    in_channels: int,
    sample_index: int,
) -> tuple[np.ndarray, str]:
    root = Path(dataset_path)
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
    search_root = root / "Testing" if (root / "Testing").is_dir() else root
    files = sorted(
        p for p in search_root.rglob("*") if p.is_file() and p.suffix.lower() in exts
    )
    if not files:
        raise FileNotFoundError(f"No MRI image files found under {dataset_path}")

    idx = max(0, min(int(sample_index), len(files) - 1))
    chosen = files[idx]
    try:
        label = TumorClass.fromName(chosen.parent.name).name
    except ValueError:
        label = chosen.parent.name

    raw_bytes = tf.io.read_file(str(chosen))
    img = tf.image.decode_image(raw_bytes, channels=1, expand_animations=False)
    img = tf.image.resize(img, [input_size, input_size])
    arr = tf.cast(img, tf.float32).numpy()
    arr = (arr - float(arr.mean())) / (float(arr.std()) + 1e-8)
    if in_channels > 1:
        arr = np.repeat(arr, in_channels, axis=-1)
    return arr[None, ...], f"Disk[{idx}] ({label}: {chosen.name})"


def _get_reference_sample(
    ref_row: dict,
    dataset_path: str | None,
    image_path: str | None,
    seed: int,
    sample_index: int,
) -> tuple[np.ndarray, str]:
    input_size = int(ref_row["input_size"])
    prep_spec = ExperimentSpec(
        stage="prep",
        name="viz_ref",
        crop_to_brain=False,
        n4_bias=False,
        input_size=input_size,
        aug_copies=0,
        aug_preset=str(ref_row.get("aug_preset") or "none"),
        denoise_method="none",
        intensity_norm="none",
        contrast_method="none",
        edge_filter="none",
        feature_channels=str(ref_row.get("feature_channels") or "none"),
        foreground_zscore=False,
        seed=seed,
    )
    in_channels = prep_spec.num_channels()

    if image_path is not None:
        raw_bytes = tf.io.read_file(image_path)
        img = tf.image.decode_image(raw_bytes, channels=1, expand_animations=False)
        img = tf.image.resize(img, [input_size, input_size])
        arr = tf.cast(img, tf.float32).numpy()
        arr = (arr - float(arr.mean())) / (float(arr.std()) + 1e-8)
        if in_channels > 1:
            arr = np.repeat(arr, in_channels, axis=-1)
        return arr[None, ...], f"Custom Image: {Path(image_path).name}"

    if dataset_path is None or not Path(dataset_path).exists():
        raise FileNotFoundError(
            "Provide either a valid --dataset path or --image path."
        )

    orig_load = DatasetManager.loadDataset
    sig = inspect.signature(orig_load)
    accepts_kwargs = any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
    )

    def _compat_load(self, *args, **kwargs):
        if not accepts_kwargs:
            kwargs = {k: v for k, v in kwargs.items() if k in sig.parameters}
        return orig_load(self, *args, **kwargs)

    had_verify = hasattr(DatasetManager, "verifySplitIndependence")
    orig_verify = getattr(DatasetManager, "verifySplitIndependence", None)

    DatasetManager.loadDataset = _compat_load
    if not had_verify:
        DatasetManager.verifySplitIndependence = staticmethod(lambda *a, **kw: None)

    try:
        tmp_dir = Path(tempfile.gettempdir()) / "neurolens_viz_cache"
        tb = Testbench(
            dataset_path=dataset_path,
            output_csv=str(tmp_dir / "_viz_tmp.csv"),
            work_dir=str(tmp_dir),
            train_per_class=int(ref_row["train_per_class"]),
            val_total=int(ref_row["val_total"]),
            input_size=input_size,
            aug_copies=0,
            seeds=[seed],
            resume=False,
            verbose=0,
        )
        split = tb.build_stratified_split(seed)
        _, _, X_val, y_val, X_test, y_test, _, _ = tb._prepare_split_arrays(
            split, prep_spec, include_test=True
        )
        pool_X = X_test if (X_test is not None and len(X_test) > 0) else X_val
        pool_y = y_test if (y_test is not None and len(y_test) > 0) else y_val
        split_tag = "Test" if (X_test is not None and len(X_test) > 0) else "Val"

        idx = max(0, min(int(sample_index), len(pool_X) - 1))
        class_names = [c.name for c in TumorClass]
        true_label = class_names[int(pool_y[idx])]
        return pool_X[idx : idx + 1].astype(np.float32), f"{split_tag}[{idx}] ({true_label})"
    except Exception as exc:
        print(f"[WARN] Testbench split loader failed ({exc}); using direct disk MRI.")
        return _load_direct_disk_sample(dataset_path, input_size, in_channels, sample_index)
    finally:
        DatasetManager.loadDataset = orig_load
        if not had_verify and hasattr(DatasetManager, "verifySplitIndependence"):
            delattr(DatasetManager, "verifySplitIndependence")
        elif had_verify:
            DatasetManager.verifySplitIndependence = orig_verify


def _render_feature_grid(
    records: List[dict],
    step_key: str,
    in_vis: np.ndarray,
    sample_desc: str,
    seed: int,
    viz_mode: str,
    cmap: str,
    out_dir: Path,
    file_prefix: str,
    title_prefix: str,
    max_rows_per_page: int,
    dpi: int,
) -> None:
    n_steps = max(len(r[step_key]) for r in records)
    n_cols = 1 + n_steps
    block_header_colors = {
        1: "#1D4ED8",
        2: "#047857",
        3: "#7C3AED",
        4: "#B45309",
    }

    n_pages = (len(records) + max_rows_per_page - 1) // max_rows_per_page
    for page in range(n_pages):
        chunk = records[page * max_rows_per_page : (page + 1) * max_rows_per_page]
        n_rows = len(chunk)

        cell_w = 2.05 if n_steps > 6 else 2.55
        fig, axes = plt.subplots(
            n_rows,
            n_cols,
            figsize=(cell_w * n_cols + 2.5, 2.25 * n_rows + 1.15),
            squeeze=False,
        )

        for r_idx, rec in enumerate(chunk):
            ax_in = axes[r_idx, 0]
            ax_in.imshow(in_vis, cmap="gray", vmin=0.0, vmax=1.0)
            ax_in.set_xticks([])
            ax_in.set_yticks([])
            if r_idx == 0:
                ax_in.set_title("Input MRI", fontsize=9.5, fontweight="bold")

            row_label = (
                f"{rec['name']}\n"
                f"conv: {rec['conv_act']}\n"
                f"head: {rec['head_act']}\n"
                f"f1_ema: {rec['f1_ema']:.4f}\n"
                f"pred: {rec['pred_str']}"
            )
            ax_in.set_ylabel(
                row_label,
                rotation=0,
                ha="right",
                va="center",
                fontsize=8.0,
                fontweight="bold" if "csinelu" in _norm_act_name(rec["name"]) else "normal",
                labelpad=10,
            )

            steps = rec[step_key]
            for c_idx in range(n_steps):
                ax = axes[r_idx, c_idx + 1]
                ax.set_xticks([])
                ax.set_yticks([])
                if c_idx >= len(steps):
                    ax.axis("off")
                    continue

                b_num, step_title, fmap = steps[c_idx]
                vis_2d = _collapse_feature_map(fmap, mode=viz_mode)
                ax.imshow(vis_2d, cmap=cmap, vmin=0.0, vmax=1.0)

                b_color = block_header_colors.get(b_num, "#111827")
                for spine in ax.spines.values():
                    spine.set_edgecolor(b_color)
                    spine.set_linewidth(1.3)

                if r_idx == 0:
                    ax.set_title(
                        step_title,
                        fontsize=8.8 if n_steps > 6 else 9.8,
                        fontweight="bold",
                        color=b_color,
                    )

                H, W, C = fmap.shape
                active_pct = float(np.mean(np.abs(fmap) > 1e-6)) * 100.0
                ax.text(
                    0.03,
                    0.04,
                    f"{H}×{W}×{C} | {active_pct:.0f}%",
                    transform=ax.transAxes,
                    fontsize=6.6,
                    color="white",
                    bbox=dict(
                        boxstyle="round,pad=0.16",
                        facecolor="black",
                        alpha=0.60,
                        edgecolor="none",
                    ),
                )

        page_suffix = f"_part{page + 1}" if n_pages > 1 else ""
        out_path = out_dir / f"{file_prefix}{page_suffix}.png"
        fig.suptitle(
            f"{title_prefix} — Sample: {sample_desc} (mode={viz_mode}, seed={seed})",
            fontsize=11.5,
            fontweight="bold",
            y=1.006,
        )
        _save_fig(fig, out_path, dpi)


def plot_conv_and_intra_block_rows(
    metrics_rows: List[dict],
    work_dir: Path,
    out_dir: Path,
    *,
    dataset_path: str | None = "../data/images",
    image_path: str | None = None,
    stages: Sequence[str] = ("1_activations", "2_combos"),
    include_baseline: bool = False,
    include_pool_diagonals: bool = True,
    seed: int = 42,
    sample_index: int = 0,
    viz_mode: str = "mean",
    cmap: str = "magma",
    dropout_rate: float = 0.25,
    max_rows_per_page: int = 16,
    dpi: int = 180,
) -> None:
    filtered = _filter_metrics_rows(metrics_rows)
    rows_seed = [r for r in filtered if int(r["seed"]) == int(seed)]
    if not rows_seed:
        print(f"[SKIP] Conv feature maps: seed {seed} not found in filtered metrics CSV.")
        return

    selected_parts: List[dict] = []
    if include_baseline:
        base_rows = [
            r
            for r in rows_seed
            if r["stage"] == "1_activations" and _norm_act_name(r["experiment_name"]) == "swish"
        ]
        if base_rows:
            selected_parts.append(base_rows[0])

    stage_rows = [r for r in rows_seed if r["stage"] in stages]

    if include_pool_diagonals and "2_combos" in stages:
        s2_only = [r for r in rows_seed if r["stage"] == "2_combos"]
        pool_acts = {r["conv_activation"] for r in s2_only} | {
            r["head_activation"] for r in s2_only
        }
        diag_rows = [
            r
            for r in rows_seed
            if r["stage"] == "1_activations" and r["experiment_name"] in pool_acts
        ]
        stage_rows.extend(diag_rows)

    stage_rows.sort(key=lambda r: float(r["best_val_ema_balanced_f1"]), reverse=True)
    selected_parts.extend(stage_rows)

    seen_pairs: set[tuple[str, str]] = set()
    runs_list: List[dict] = []
    for r in selected_parts:
        pair = (r["conv_activation"], r["head_activation"])
        if pair not in seen_pairs:
            seen_pairs.add(pair)
            runs_list.append(r)

    if not runs_list:
        print("[SKIP] Conv feature maps: no matching unfiltered runs found.")
        return

    x_sample, sample_desc = _get_reference_sample(
        rows_seed[0], dataset_path, image_path, seed=seed, sample_index=sample_index
    )
    x_tensor = tf.constant(x_sample, dtype=tf.float32)

    in_slice = x_sample[0, ..., 0]
    in_vis = (in_slice - in_slice.min()) / (in_slice.max() - in_slice.min() + 1e-8)

    class_names = [c.name for c in TumorClass]
    records = []
    for r in runs_list:
        safe_name = str(r["experiment_name"]).replace("+", "_plus_")
        run_dir = (
            work_dir
            / f"run_{int(r['run_id']):04d}_{r['stage']}_{safe_name}_s{int(r['seed'])}"
        )
        if not (run_dir / "model.weights.h5").exists():
            print(f"[WARN] Skipping {r['experiment_name']}: weights not found in {run_dir}")
            continue

        act_arg: ActivationSpecType = (
            str(r["conv_activation"])
            if r["conv_activation"] == r["head_activation"]
            else (str(r["conv_activation"]), str(r["head_activation"]))
        )
        model, _, _ = _load_saved_model(
            run_dir, activation_arg=act_arg, dropout_rate=dropout_rate
        )
        full_steps, block_posts, probs = _extract_full_pipeline_trace(model, x_tensor)
        pred_idx = int(np.argmax(probs))
        pred_str = f"{class_names[pred_idx]} ({probs[pred_idx] * 100:.1f}%)"

        records.append(
            {
                "name": str(r["experiment_name"]),
                "conv_act": str(r["conv_activation"]),
                "head_act": str(r["head_activation"]),
                "f1_ema": float(r["best_val_ema_balanced_f1"]),
                "pred_str": pred_str,
                "full_steps": full_steps,
                "block_posts": block_posts,
            }
        )

        del model
        tf.keras.backend.clear_session()
        gc.collect()

    if not records:
        print("[SKIP] Conv feature maps: no saved weights could be loaded.")
        return

    _render_feature_grid(
        records=records,
        step_key="block_posts",
        in_vis=in_vis,
        sample_desc=sample_desc,
        seed=seed,
        viz_mode=viz_mode,
        cmap=cmap,
        out_dir=out_dir,
        file_prefix="07a_conv_blocks_post_activation",
        title_prefix="Post-Activation Feature Maps per Conv Block",
        max_rows_per_page=max_rows_per_page,
        dpi=dpi,
    )

    _render_feature_grid(
        records=records,
        step_key="full_steps",
        in_vis=in_vis,
        sample_desc=sample_desc,
        seed=seed,
        viz_mode=viz_mode,
        cmap=cmap,
        out_dir=out_dir,
        file_prefix="07b_full_conv_bn_act_pool_trace",
        title_prefix="Full Intra-Block Trace (Conv2D -> BatchNorm -> Activation -> MaxPool)",
        max_rows_per_page=max_rows_per_page,
        dpi=dpi,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate all statistical charts + intermediate Conv/BN/AF/MaxPool feature-map rows"
    )
    parser.add_argument(
        "--metrics",
        type=str,
        default="results/testbench_activations_metrics.csv",
    )
    parser.add_argument(
        "--epochs",
        type=str,
        default="results/testbench_activations_epochs.csv",
    )
    parser.add_argument(
        "--stats",
        type=str,
        default="results/activation_statistical_comparison.csv",
    )
    parser.add_argument(
        "--work-dir",
        type=str,
        default="results/testbench_activation_runs",
    )
    parser.add_argument(
        "--out-dir",
        type=str,
        default="results/plots_activations",
    )
    parser.add_argument("--dataset", type=str, default="../data/images")
    parser.add_argument("--image", type=str, default=None)
    parser.add_argument(
        "--stages",
        type=str,
        nargs="+",
        default=["1_activations", "2_combos"],
        help="Stages to render in conv layer rows (e.g. 1_activations, 2_combos)",
    )
    parser.add_argument("--no-baseline", action="store_true")
    parser.add_argument("--no-diagonals", action="store_true")
    parser.add_argument("--skip-conv-maps", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--sample-index", type=int, default=0)
    parser.add_argument(
        "--viz-mode",
        type=str,
        choices=["mean", "max", "top_channel", "grid2x2"],
        default="mean",
    )
    parser.add_argument("--cmap", type=str, default="magma")
    parser.add_argument("--dropout", type=float, default=0.25)
    parser.add_argument("--max-rows", type=int, default=16)
    parser.add_argument("--dpi", type=int, default=180)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    _configure_style()

    metrics_path = Path(args.metrics)
    if not metrics_path.exists():
        raise FileNotFoundError(f"Metrics CSV not found: {metrics_path}")

    metrics_rows = _filter_metrics_rows(_read_csv_rows(metrics_path))
    if not metrics_rows:
        raise ValueError(
            "No unfiltered rows found for the allowed activations in metrics CSV."
        )

    allowed_run_ids = {
        r["run_id"] for r in metrics_rows if r.get("run_id") is not None
    }
    epoch_rows = _filter_epoch_rows(
        _read_csv_rows(Path(args.epochs)), allowed_run_ids
    )
    stats_rows = _filter_stats_rows(_read_csv_rows(Path(args.stats)))
    out_dir = Path(args.out_dir)

    plot_stage1_leaderboard(metrics_rows, out_dir, args.dpi)
    plot_stage2_combo_heatmap(metrics_rows, out_dir, args.dpi)
    plot_efficiency_pareto(metrics_rows, out_dir, args.dpi)
    plot_training_curves(epoch_rows, metrics_rows, out_dir, args.dpi)
    plot_stage3_verification(metrics_rows, stats_rows, out_dir, args.dpi)
    plot_per_class_and_cm(metrics_rows, out_dir, args.dpi)

    if not args.skip_conv_maps:
        plot_conv_and_intra_block_rows(
            metrics_rows=metrics_rows,
            work_dir=Path(args.work_dir),
            out_dir=out_dir,
            dataset_path=args.dataset,
            image_path=args.image,
            stages=args.stages,
            include_baseline=False,
            include_pool_diagonals=not args.no_diagonals,
            seed=args.seed,
            sample_index=args.sample_index,
            viz_mode=args.viz_mode,
            cmap=args.cmap,
            dropout_rate=args.dropout,
            max_rows_per_page=args.max_rows,
            dpi=args.dpi,
        )


if __name__ == "__main__":
    main()
