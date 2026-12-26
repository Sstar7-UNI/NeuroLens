#!/usr/bin/env bash
set -Eeuo pipefail

# ==============================================================================
# NeuroLens architecture testbench launcher
# Supports: native Linux (including Debian), Google Colab, WSL, Git Bash/MSYS.
# Python is always run as the invoking user, never through sudo.
# ==============================================================================

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

IS_COLAB=0
IS_WINDOWS=0
IS_WSL=0

if [[ -n "${COLAB_RELEASE_TAG:-}" ]] || \
   [[ -d "/content" && ( -n "${COLAB_GPU:-}" || -n "${GCS_READ_CACHE_BLOCK_SIZE_MB:-}" ) ]]; then
    IS_COLAB=1
    ENV_NAME="Google Colab"
elif [[ "${OSTYPE:-}" == msys* || "${OSTYPE:-}" == cygwin* || "${OSTYPE:-}" == win32* || -n "${MSYSTEM:-}" ]]; then
    IS_WINDOWS=1
    ENV_NAME="Windows ($(uname -s 2>/dev/null || echo MSYS))"
elif [[ -f /proc/version ]] && grep -qiE 'microsoft|wsl' /proc/version 2>/dev/null; then
    IS_WSL=1
    ENV_NAME="Windows (WSL)"
else
    ENV_NAME="Local Linux"
fi

# ==============================================================================
# Project root discovery
# Override with: PROJECT_ROOT=/path/to/NeuroLens
# ==============================================================================
has_project_layout() {
    local root="$1"
    [[ -d "${root}/src/neurolens" || \
       -d "${root}/neurolens/src/neurolens" || \
       -d "${root}/neurolens/src" ]]
}

if [[ -n "${PROJECT_ROOT:-}" ]]; then
    DEFAULT_PROJECT_ROOT="${PROJECT_ROOT}"
elif [[ "${IS_COLAB}" -eq 1 ]]; then
    if has_project_layout "/content/NeuroLens"; then
        DEFAULT_PROJECT_ROOT="/content/NeuroLens"
    elif has_project_layout "${SCRIPT_DIR}"; then
        DEFAULT_PROJECT_ROOT="${SCRIPT_DIR}"
    elif has_project_layout "$(pwd)"; then
        DEFAULT_PROJECT_ROOT="$(pwd)"
    else
        DEFAULT_PROJECT_ROOT="$(pwd)"
    fi
else
    DEFAULT_PROJECT_ROOT="${SCRIPT_DIR}"
    for candidate in \
        "${SCRIPT_DIR}" \
        "${SCRIPT_DIR}/.." \
        "$(pwd)" \
        "${HOME:-}/PycharmProjects/NeuroLens"; do
        if [[ -n "${candidate}" ]] && has_project_layout "${candidate}"; then
            DEFAULT_PROJECT_ROOT="$(cd "${candidate}" && pwd)"
            break
        fi
    done
fi

PROJECT_ROOT="${PROJECT_ROOT:-${DEFAULT_PROJECT_ROOT}}"
PROJECT_ROOT="$(cd "${PROJECT_ROOT}" 2>/dev/null && pwd)" || {
    echo "[ERROR] Project root does not exist: ${PROJECT_ROOT}" >&2
    exit 1
}

# Find source root. The directory must contain the Python package directory.
SRC_ROOT=""
for candidate in \
    "${PROJECT_ROOT}/src" \
    "${PROJECT_ROOT}/neurolens/src" \
    "${SCRIPT_DIR}/src" \
    "${SCRIPT_DIR}/neurolens/src"; do
    if [[ -d "${candidate}/neurolens" ]]; then
        SRC_ROOT="$(cd "${candidate}" && pwd)"
        break
    fi
done

if [[ -z "${SRC_ROOT}" ]]; then
    echo "[ERROR] Could not locate the Python package directory 'neurolens'." >&2
    echo "        Set PROJECT_ROOT to the project directory containing src/neurolens" >&2
    exit 1
fi

# Dataset directory: accept both common project layouts.
if [[ -n "${DATASET_DIR:-}" ]]; then
    DATASET_DIR="${DATASET_DIR}"
else
    DATASET_DIR=""
    for candidate in \
        "${PROJECT_ROOT}/neurolens/data/images" \
        "${PROJECT_ROOT}/data/images" \
        "${SCRIPT_DIR}/data/images"; do
        if [[ -d "${candidate}" ]]; then
            DATASET_DIR="${candidate}"
            break
        fi
    done
    [[ -n "${DATASET_DIR}" ]] || DATASET_DIR="${PROJECT_ROOT}/neurolens/data/images"
fi

TESTING_DIR="${TESTING_DIR:-${DATASET_DIR}/Testing}"
RESULTS_DIR="${RESULTS_DIR:-${PROJECT_ROOT}/results}"

# ==============================================================================
# Script resolution
# ==============================================================================
resolve_script() {
    local name="$1"
    local candidate=""
    local hit=""

    for candidate in \
        "${name}" \
        "${SCRIPT_DIR}/${name}" \
        "${SRC_ROOT}/neurolens/${name}" \
        "${SRC_ROOT}/neurolens/evaluation/${name}" \
        "${PROJECT_ROOT}/${name}" \
        "${PROJECT_ROOT}/neurolens/${name}" \
        "${PROJECT_ROOT}/neurolens/src/neurolens/${name}" \
        "${PROJECT_ROOT}/neurolens/src/neurolens/evaluation/${name}"; do
        if [[ -f "${candidate}" ]]; then
            printf '%s\n' "${candidate}"
            return 0
        fi
    done

    if [[ -d "${PROJECT_ROOT}" ]]; then
        hit="$(find "${PROJECT_ROOT}" \
            \( -name .git -o -name .venv -o -name venv -o -name __pycache__ \) -prune \
            -o -iname "${name}" -type f -print -quit 2>/dev/null || true)"
    fi

    if [[ -n "${hit}" ]]; then
        printf '%s\n' "${hit}"
        return 0
    fi

    echo "[ERROR] Missing script: ${name}" >&2
    exit 1
}

ARCH_TB="$(resolve_script "${ARCH_TB:-ArchitectureTestbench.py}")"

# ==============================================================================
# Python selection
# ==============================================================================
PYTHON_BIN="${PYTHON_BIN:-}"
if [[ -z "${PYTHON_BIN}" ]]; then
    if [[ "${IS_WINDOWS}" -eq 1 ]]; then
        if [[ -n "${VIRTUAL_ENV:-}" && -x "${VIRTUAL_ENV}/Scripts/python.exe" ]]; then
            PYTHON_BIN="${VIRTUAL_ENV}/Scripts/python.exe"
        elif [[ -n "${VIRTUAL_ENV:-}" && -x "${VIRTUAL_ENV}/bin/python" ]]; then
            PYTHON_BIN="${VIRTUAL_ENV}/bin/python"
        elif command -v python >/dev/null 2>&1; then
            PYTHON_BIN="python"
        elif command -v py >/dev/null 2>&1; then
            PYTHON_BIN="py -3"
        fi
    else
        if [[ -n "${VIRTUAL_ENV:-}" && -x "${VIRTUAL_ENV}/bin/python" ]]; then
            PYTHON_BIN="${VIRTUAL_ENV}/bin/python"
        elif [[ -x "${SCRIPT_DIR}/../.venv/bin/python" ]]; then
            PYTHON_BIN="${SCRIPT_DIR}/../.venv/bin/python"
        elif [[ -x "${PROJECT_ROOT}/.venv/bin/python" ]]; then
            PYTHON_BIN="${PROJECT_ROOT}/.venv/bin/python"
        elif command -v python3 >/dev/null 2>&1; then
            PYTHON_BIN="python3"
        elif command -v python >/dev/null 2>&1; then
            PYTHON_BIN="python"
        fi
    fi
fi

if [[ -z "${PYTHON_BIN}" ]]; then
    echo "[ERROR] Python was not found. Set PYTHON_BIN to your Python executable." >&2
    exit 1
fi

PYTHON_CMD=()
if [[ "${PYTHON_BIN}" == "py -3" ]]; then
    PYTHON_CMD=(py -3)
else
    PYTHON_CMD=("${PYTHON_BIN}")
fi

if ! "${PYTHON_CMD[@]}" --version; then
    echo "[ERROR] Python executable failed: ${PYTHON_BIN}" >&2
    exit 1
fi

# ==============================================================================
# CPU sizing and TensorFlow runtime settings
# ==============================================================================
if [[ "${IS_WINDOWS}" -eq 1 ]]; then
    NUM_CPUS="${NUMBER_OF_PROCESSORS:-$(nproc --all 2>/dev/null || echo 4)}"
else
    NUM_CPUS="$(nproc --all 2>/dev/null || getconf _NPROCESSORS_ONLN 2>/dev/null || echo 4)"
fi

PHYSICAL_CORES="${NUM_CPUS}"
if command -v lscpu >/dev/null 2>&1; then
    detected_cores="$(lscpu -p=CORE,SOCKET 2>/dev/null | grep -v '^#' | sort -u | wc -l | tr -d ' ')"
    if [[ "${detected_cores}" =~ ^[0-9]+$ ]] && (( detected_cores > 0 )); then
        PHYSICAL_CORES="${detected_cores}"
    fi
fi

TF_INTRAOP_THREADS="${TF_INTRAOP_THREADS:-${PHYSICAL_CORES}}"
TF_INTEROP_THREADS="${TF_INTEROP_THREADS:-2}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-${PHYSICAL_CORES}}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-${PHYSICAL_CORES}}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-${PHYSICAL_CORES}}"
export NUMEXPR_NUM_THREADS="${NUMEXPR_NUM_THREADS:-${PHYSICAL_CORES}}"
export TF_NUM_INTRAOP_THREADS="${TF_NUM_INTRAOP_THREADS:-${TF_INTRAOP_THREADS}}"
export TF_NUM_INTEROP_THREADS="${TF_NUM_INTEROP_THREADS:-${TF_INTEROP_THREADS}}"

export TF_ENABLE_ONEDNN_OPTS="${TF_ENABLE_ONEDNN_OPTS:-1}"
export TF_FORCE_GPU_ALLOW_GROWTH="${TF_FORCE_GPU_ALLOW_GROWTH:-true}"
export CUDA_DEVICE_ORDER="${CUDA_DEVICE_ORDER:-PCI_BUS_ID}"
export TF_CUDNN_USE_AUTOTUNE="${TF_CUDNN_USE_AUTOTUNE:-1}"
export TF_CUDNN_DETERMINISTIC="${TF_CUDNN_DETERMINISTIC:-0}"
export TF_GPU_THREAD_MODE="${TF_GPU_THREAD_MODE:-gpu_private}"
export TF_GPU_THREAD_COUNT="${TF_GPU_THREAD_COUNT:-2}"
export TF_CPP_MIN_LOG_LEVEL="${TF_CPP_MIN_LOG_LEVEL:-2}"

# ArchitectureTestbench calls tf.config.optimizer.set_jit(False) internally;
# keep XLA off by default here unless explicitly opted in.
USE_XLA="${USE_XLA:-0}"
if [[ "${USE_XLA}" == "1" ]]; then
    export TF_XLA_FLAGS="${TF_XLA_FLAGS:---tf_xla_auto_jit=2 --tf_xla_cpu_global_jit}"
fi

if [[ "${IS_WINDOWS}" -eq 1 ]]; then
    export PYTHONPATH="${SRC_ROOT};${PROJECT_ROOT};${SCRIPT_DIR}${PYTHONPATH:+;${PYTHONPATH}}"
else
    export PYTHONPATH="${SRC_ROOT}:${PROJECT_ROOT}:${SCRIPT_DIR}${PYTHONPATH:+:${PYTHONPATH}}"
fi

# ==============================================================================
# Optional native-Linux tuning. Never runs in Colab, WSL or Windows.
# No power-limit/clock overclocking, swappiness changes or THP forcing.
# ==============================================================================
ENABLE_HOST_TUNING="${ENABLE_HOST_TUNING:-1}"
HAS_SUDO=0
ORIG_GOVERNOR=""
SUDO_KEEPALIVE_PID=""

cleanup() {
    local gov=""

    if [[ "${HAS_SUDO}" -eq 1 && -n "${ORIG_GOVERNOR}" ]]; then
        for gov in /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor; do
            [[ -e "${gov}" ]] || continue
            printf '%s\n' "${ORIG_GOVERNOR}" | sudo tee "${gov}" >/dev/null 2>&1 || true
        done
    fi

    if [[ -n "${SUDO_KEEPALIVE_PID}" ]]; then
        kill "${SUDO_KEEPALIVE_PID}" 2>/dev/null || true
        wait "${SUDO_KEEPALIVE_PID}" 2>/dev/null || true
    fi
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

if [[ "${ENABLE_HOST_TUNING}" == "1" && \
      "${IS_COLAB}" -eq 0 && "${IS_WINDOWS}" -eq 0 && "${IS_WSL}" -eq 0 ]]; then
    if command -v sudo >/dev/null 2>&1 && [[ -f /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor ]]; then
        if sudo -v; then
            HAS_SUDO=1
            ORIG_GOVERNOR="$(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor 2>/dev/null || true)"

            ( while sleep 50; do sudo -n true 2>/dev/null || exit; done ) &
            SUDO_KEEPALIVE_PID=$!

            if grep -qw 'performance' /sys/devices/system/cpu/cpu0/cpufreq/scaling_available_governors 2>/dev/null; then
                echo "[HOST] Temporarily setting CPU governor to performance (was: ${ORIG_GOVERNOR})."
                for gov in /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor; do
                    [[ -e "${gov}" ]] || continue
                    echo performance | sudo tee "${gov}" >/dev/null 2>&1 || true
                done
                if command -v cpupower >/dev/null 2>&1; then
                    sudo cpupower frequency-set -g performance >/dev/null 2>&1 || true
                fi
            else
                echo "[HOST] Performance governor unavailable; leaving CPU policy unchanged."
            fi
        else
            echo "[HOST] sudo authentication unavailable; continuing without governor tuning."
        fi
    else
        echo "[HOST] CPU frequency governor interface or sudo unavailable; skipping host tuning."
    fi
elif [[ "${IS_COLAB}" -eq 1 ]]; then
    echo "[COLAB] Host CPU/GPU clocks and power limits are managed by Colab; not modifying them."
elif [[ "${IS_WSL}" -eq 1 ]]; then
    echo "[WSL] Host power policy is managed by Windows; skipping Linux governor tuning."
elif [[ "${IS_WINDOWS}" -eq 1 ]]; then
    echo "[WINDOWS] Skipping Linux governor tuning."
fi

# ==============================================================================
# Hardware / TensorFlow preflight
# ==============================================================================
echo "================================================================="
echo "Environment          : ${ENV_NAME}"
echo "Project Root         : ${PROJECT_ROOT}"
echo "Python Binary        : ${PYTHON_BIN}"
echo "Script Dir           : ${SCRIPT_DIR}"
echo "Source Root          : ${SRC_ROOT}"
echo "CPU Threads Detected : ${NUM_CPUS} logical / ${PHYSICAL_CORES} physical"
echo "TF CPU Threads       : intra=${TF_NUM_INTRAOP_THREADS}, inter=${TF_NUM_INTEROP_THREADS}"
echo "================================================================="

GPU_AVAILABLE=0
if command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi >/dev/null 2>&1; then
    GPU_AVAILABLE=1
    echo "NVIDIA GPU information:"
    nvidia-smi --query-gpu=name,driver_version,memory.total,power.limit,compute_cap \
        --format=csv,noheader 2>/dev/null || nvidia-smi 2>/dev/null || true
else
    echo "[INFO] nvidia-smi unavailable; TensorFlow will determine GPU visibility."
fi

"${PYTHON_CMD[@]}" - <<'PY'
import os
import sys

try:
    import tensorflow as tf
except Exception as exc:
    print(f"[ERROR] TensorFlow import failed: {exc}", file=sys.stderr)
    raise SystemExit(1)

print(f"TensorFlow Version   : {tf.__version__}")
print(f"CUDA Built           : {tf.test.is_built_with_cuda()}")
gpus = tf.config.list_physical_devices("GPU")
cpus = tf.config.list_physical_devices("CPU")
print(f"TF Visible CPUs      : {len(cpus)}")
print(f"TF Visible GPUs      : {len(gpus)} -> {[g.name for g in gpus]}")
print(f"TF GPU memory growth : {os.environ.get('TF_FORCE_GPU_ALLOW_GROWTH', 'not set')}")
PY

# ==============================================================================
# Experiment hyperparameters (all can be overridden through environment vars)
# ==============================================================================
ALL_DATA="${ALL_DATA:-1}"
TRAIN_PER_CLASS="${TRAIN_PER_CLASS:-150}"
VAL_TOTAL="${VAL_TOTAL:-1120}"
INPUT_SIZE="${INPUT_SIZE:-128}"
AUG_COPIES="${AUG_COPIES:-8}"
AUG_PRESET="${AUG_PRESET:-mri_full}"

CROP_TO_BRAIN="${CROP_TO_BRAIN:-0}"
N4_BIAS="${N4_BIAS:-0}"
FOREGROUND_ZSCORE="${FOREGROUND_ZSCORE:-0}"
DENOISE="${DENOISE:-none}"
INTENSITY_NORM="${INTENSITY_NORM:-none}"
CONTRAST="${CONTRAST:-none}"
EDGE_FILTER="${EDGE_FILTER:-none}"
FEATURE_CHANNELS="${FEATURE_CHANNELS:-none}"

ACTIVATION="${ACTIVATION:-relu}"
CONV_ACTIVATION="${CONV_ACTIVATION:-}"
HEAD_ACTIVATION="${HEAD_ACTIVATION:-}"
NO_CONV_BIAS="${NO_CONV_BIAS:-0}"
ARCHITECTURES="${ARCHITECTURES:-}"

BATCH_SIZE="${BATCH_SIZE:-64}"
EPOCHS="${EPOCHS:-60}"
PATIENCE="${PATIENCE:-10}"
LR="${LR:-0.001}"
WEIGHT_DECAY="${WEIGHT_DECAY:-0.0001}"
DROPOUT="${DROPOUT:-0.25}"
EMA_ALPHA="${EMA_ALPHA:-0.4}"
VERIFY_TOP_K="${VERIFY_TOP_K:-4}"
VERIFY_ALL="${VERIFY_ALL:-0}"
FRESH="${FRESH:-0}"
MIXED_PRECISION="${MIXED_PRECISION:-1}"
XLA_STEP="${XLA_STEP:-1}"
VERBOSE="${VERBOSE:-2}"

SEEDS_CSV="${SEEDS:-42,100,2026}"
SEEDS=()
IFS=',' read -r -a _raw_seeds <<< "${SEEDS_CSV// /,}"
for _s in "${_raw_seeds[@]}"; do
    [[ -n "${_s}" ]] && SEEDS+=("${_s}")
done

if [[ "${#SEEDS[@]}" -eq 0 ]]; then
    echo "[ERROR] SEEDS must contain at least one integer (e.g. SEEDS=42,100,2026)." >&2
    exit 1
fi
for seed in "${SEEDS[@]}"; do
    if [[ ! "${seed}" =~ ^[0-9]+$ ]]; then
        echo "[ERROR] Invalid seed '${seed}'. Use comma-separated non-negative integers." >&2
        exit 1
    fi
done

ARCH_LIST=()
if [[ -n "${ARCHITECTURES// /}" ]]; then
    IFS=',' read -r -a _raw_archs <<< "${ARCHITECTURES// /,}"
    for _a in "${_raw_archs[@]}"; do
        [[ -n "${_a}" ]] && ARCH_LIST+=("${_a}")
    done
fi

STRICT_CONFIG_CHECK="${STRICT_CONFIG_CHECK:-1}"

ARCH_METRICS="${RESULTS_DIR}/testbench_architectures_metrics.csv"
ARCH_EPOCHS="${RESULTS_DIR}/testbench_architectures_epochs.csv"
ARCH_STATS="${RESULTS_DIR}/architecture_statistical_comparison.csv"
ARCH_WORK="${RESULTS_DIR}/testbench_architecture_runs"
CONFIG_SNAPSHOT="${RESULTS_DIR}/effective_architecture_config.json"

mkdir -p "${RESULTS_DIR}" "${ARCH_WORK}"

ARCH_SOURCE="${SRC_ROOT}/neurolens/evaluation/ArchitectureTestbench.py"
if grep -q ' + self\._mode_tag,' "${ARCH_SOURCE}"; then
    sed -i 's/ + self\._mode_tag,/,/' "${ARCH_SOURCE}"
fi

if [[ -f "${ARCH_METRICS}" ]]; then
    if [[ ! -d "${RESULTS_DIR}_backup" ]]; then
        cp -r "${RESULTS_DIR}" "${RESULTS_DIR}_backup"
    fi
    for csv_file in "${ARCH_METRICS}" "${ARCH_EPOCHS}"; do
        if [[ -f "${csv_file}" ]]; then
            sed -i -E 's/\+mp\+xla,|\+mp,|\+xla,/,/g' "${csv_file}"
        fi
    done
fi

"${PYTHON_CMD[@]}" - "${ARCH_METRICS}" <<'PY_SAVED'
import csv
import os
import sys

path = sys.argv[1]
rows = []
if os.path.isfile(path):
    with open(path, newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
print(f"[SAVED] {len(rows)} finished run(s) in {path}")
for row in rows:
    print(f"[SAVED]   {row['stage']} :: {row['experiment_name']} (seed={row['seed']})")
PY_SAVED

if [[ ! -d "${TESTING_DIR}" ]]; then
    echo "[ERROR] Testing directory not found: ${TESTING_DIR}" >&2
    echo "        Override with: TESTING_DIR=/path/to/Testing DATASET_DIR=/path/to/images ./run_architecture_testbench.sh" >&2
    exit 1
fi

# ==============================================================================
# Configuration contract audit
# ==============================================================================
SEEDS_CSV_FOR_AUDIT="$(IFS=,; echo "${SEEDS[*]}")"
ARCHS_CSV_FOR_AUDIT=""
if [[ "${#ARCH_LIST[@]}" -gt 0 ]]; then
    ARCHS_CSV_FOR_AUDIT="$(IFS=,; echo "${ARCH_LIST[*]}")"
fi

PYTHONPATH="${SRC_ROOT}" \
AUDIT_SEEDS="${SEEDS_CSV_FOR_AUDIT}" \
AUDIT_ARCHITECTURES="${ARCHS_CSV_FOR_AUDIT}" \
AUDIT_SNAPSHOT="${CONFIG_SNAPSHOT}" \
AUDIT_STRICT="${STRICT_CONFIG_CHECK}" \
AUDIT_ALL_DATA="${ALL_DATA}" \
AUDIT_TRAIN_PER_CLASS="${TRAIN_PER_CLASS}" \
AUDIT_VAL_TOTAL="${VAL_TOTAL}" \
AUDIT_BATCH_SIZE="${BATCH_SIZE}" \
AUDIT_EPOCHS="${EPOCHS}" \
AUDIT_PATIENCE="${PATIENCE}" \
AUDIT_LR="${LR}" \
AUDIT_WEIGHT_DECAY="${WEIGHT_DECAY}" \
AUDIT_DROPOUT="${DROPOUT}" \
AUDIT_EMA_ALPHA="${EMA_ALPHA}" \
AUDIT_AUG_COPIES="${AUG_COPIES}" \
AUDIT_AUG_PRESET="${AUG_PRESET}" \
AUDIT_INPUT_SIZE="${INPUT_SIZE}" \
AUDIT_CROP_TO_BRAIN="${CROP_TO_BRAIN}" \
AUDIT_N4_BIAS="${N4_BIAS}" \
AUDIT_FOREGROUND_ZSCORE="${FOREGROUND_ZSCORE}" \
AUDIT_DENOISE="${DENOISE}" \
AUDIT_INTENSITY_NORM="${INTENSITY_NORM}" \
AUDIT_CONTRAST="${CONTRAST}" \
AUDIT_EDGE_FILTER="${EDGE_FILTER}" \
AUDIT_FEATURE_CHANNELS="${FEATURE_CHANNELS}" \
AUDIT_ACTIVATION="${ACTIVATION}" \
AUDIT_CONV_ACTIVATION="${CONV_ACTIVATION}" \
AUDIT_HEAD_ACTIVATION="${HEAD_ACTIVATION}" \
AUDIT_NO_CONV_BIAS="${NO_CONV_BIAS}" \
AUDIT_VERIFY_TOP_K="${VERIFY_TOP_K}" \
AUDIT_VERIFY_ALL="${VERIFY_ALL}" \
AUDIT_MIXED_PRECISION="${MIXED_PRECISION}" \
AUDIT_XLA_STEP="${XLA_STEP}" \
"${PYTHON_CMD[@]}" - <<'PY_AUDIT'
import inspect
import json
import os
import sys

errors = []
config_info = {}
expected_ema = float(os.environ["AUDIT_EMA_ALPHA"])
requested_archs = [
    a.strip() for a in os.environ["AUDIT_ARCHITECTURES"].split(",") if a.strip()
]

def _norm(v: str) -> str:
    return v.strip().lower().replace("-", "_").replace(" ", "_")

try:
    from neurolens.evaluation.ArchitectureTestbench import (
        ARCHITECTURE_PRESETS,
        ArchitectureTestbench,
    )

    required_parameters = [
        "dataset_path",
        "output_csv",
        "epoch_csv",
        "stats_csv",
        "work_dir",
        "train_per_class",
        "val_total",
        "all_data",
        "input_size",
        "aug_copies",
        "aug_preset",
        "crop_to_brain",
        "n4_bias",
        "denoise_method",
        "intensity_norm",
        "contrast_method",
        "edge_filter",
        "feature_channels",
        "foreground_zscore",
        "conv_activation",
        "head_activation",
        "use_conv_bias",
        "architectures",
        "epochs",
        "batch_size",
        "learning_rate",
        "weight_decay",
        "dropout_rate",
        "patience",
        "ema_alpha",
        "verify_top_k",
        "seeds",
        "num_workers",
        "resume",
        "mixed_precision",
        "xla",
        "verbose",
    ]

    parameters = inspect.signature(ArchitectureTestbench.__init__).parameters
    missing = [name for name in required_parameters if name not in parameters]
    if missing:
        errors.append(f"ArchitectureTestbench missing constructor parameters: {missing}")

    ema_default = (
        parameters["ema_alpha"].default if "ema_alpha" in parameters else None
    )
    if ema_default != expected_ema:
        errors.append(
            f"ArchitectureTestbench.ema_alpha default is {ema_default}, expected {expected_ema}"
        )

    preset_map = {_norm(p.name): p for p in ARCHITECTURE_PRESETS}
    unknown = [a for a in requested_archs if _norm(a) not in preset_map]
    if unknown:
        errors.append(
            f"Unknown architecture preset(s): {unknown}. Available: {[p.name for p in ARCHITECTURE_PRESETS]}"
        )

    config_info = {
        "class": f"{ArchitectureTestbench.__module__}.{ArchitectureTestbench.__name__}",
        "constructor_parameters": [name for name in parameters if name != "self"],
        "ema_alpha_default": ema_default,
        "available_presets": {
            p.name: {"family": p.family, "ref_param_count": p.ref_param_count}
            for p in ARCHITECTURE_PRESETS
        },
    }
except Exception as exc:
    errors.append(f"ArchitectureTestbench interface audit failed: {exc!r}")

seeds = [
    int(v) for v in os.environ["AUDIT_SEEDS"].split(",") if v.strip()
]
conv_act = os.environ["AUDIT_CONV_ACTIVATION"] or os.environ["AUDIT_ACTIVATION"]
head_act = os.environ["AUDIT_HEAD_ACTIVATION"] or os.environ["AUDIT_ACTIVATION"]

spec = {
    "dataset_mode": "all_data" if os.environ["AUDIT_ALL_DATA"] == "1" else "per_class",
    "train_per_class": int(os.environ["AUDIT_TRAIN_PER_CLASS"]),
    "val_total": int(os.environ["AUDIT_VAL_TOTAL"]),
    "input_size": int(os.environ["AUDIT_INPUT_SIZE"]),
    "aug_copies": int(os.environ["AUDIT_AUG_COPIES"]),
    "aug_preset": os.environ["AUDIT_AUG_PRESET"],
    "preprocessing": {
        "crop_to_brain": os.environ["AUDIT_CROP_TO_BRAIN"] == "1",
        "n4_bias": os.environ["AUDIT_N4_BIAS"] == "1",
        "foreground_zscore": os.environ["AUDIT_FOREGROUND_ZSCORE"] == "1",
        "denoise_method": os.environ["AUDIT_DENOISE"],
        "intensity_norm": os.environ["AUDIT_INTENSITY_NORM"],
        "contrast_method": os.environ["AUDIT_CONTRAST"],
        "edge_filter": os.environ["AUDIT_EDGE_FILTER"],
        "feature_channels": os.environ["AUDIT_FEATURE_CHANNELS"],
    },
    "conv_activation": conv_act,
    "head_activation": head_act,
    "use_conv_bias": os.environ["AUDIT_NO_CONV_BIAS"] != "1",
    "selected_architectures": requested_archs or "all",
    "verify_all": os.environ["AUDIT_VERIFY_ALL"] == "1",
    "verify_top_k": int(os.environ["AUDIT_VERIFY_TOP_K"]),
    "batch_size": int(os.environ["AUDIT_BATCH_SIZE"]),
    "epochs": int(os.environ["AUDIT_EPOCHS"]),
    "patience": int(os.environ["AUDIT_PATIENCE"]),
    "optimizer": "AdamW (implemented inside ArchitectureTestbench)",
    "learning_rate": float(os.environ["AUDIT_LR"]),
    "weight_decay": float(os.environ["AUDIT_WEIGHT_DECAY"]),
    "dropout_rate": float(os.environ["AUDIT_DROPOUT"]),
    "ema_alpha": expected_ema,
    "mixed_precision": os.environ["AUDIT_MIXED_PRECISION"] == "1",
    "xla_step": os.environ["AUDIT_XLA_STEP"] == "1",
    "seeds": seeds,
    "testbench_interface": config_info,
    "audit_errors": errors,
}

snapshot_path = os.environ["AUDIT_SNAPSHOT"]
with open(snapshot_path, "w", encoding="utf-8") as file:
    json.dump(spec, file, indent=2)

print(f"[CONFIG] Snapshot written to {snapshot_path}")
if errors:
    for error in errors:
        print(f"[CONFIG AUDIT] {error}", file=sys.stderr)
    if os.environ["AUDIT_STRICT"] == "1":
        raise SystemExit(1)
else:
    print("[CONFIG] ArchitectureTestbench interface and presets validated successfully.")
PY_AUDIT

# ==============================================================================
# CLI compatibility helper
# Retains only options explicitly advertised by ArchitectureTestbench --help.
# ==============================================================================
filter_supported_args() {
    local script_path="$1"
    shift
    local help_text
    local flag
    local flag_name
    local supported
    local out=()

    help_text="$("${PYTHON_CMD[@]}" "${script_path}" --help 2>&1 || true)"

    while (( $# > 0 )); do
        flag="$1"
        shift

        if [[ "${flag}" == --* ]]; then
            flag_name="${flag%%=*}"
            supported=0
            if grep -Eq "(^|[^[:alnum:]_-])${flag_name}($|[=[:space:],])" <<< "${help_text}"; then
                supported=1
            fi

            if (( supported )); then
                out+=("${flag}")
                if [[ "${flag}" != *=* ]]; then
                    while (( $# > 0 )) && [[ "$1" != --* ]]; do
                        out+=("$1")
                        shift
                    done
                fi
            else
                echo "[WARN] Skipping unsupported flag '${flag_name}' for $(basename "${script_path}")." >&2
                while (( $# > 0 )) && [[ "$1" != --* ]]; do
                    shift
                done
            fi
        else
            out+=("${flag}")
        fi
    done

    if (( ${#out[@]} > 0 )); then
        printf '%s\n' "${out[@]}"
    fi
}

# ==============================================================================
# Run summary
# ==============================================================================
EFF_CONV_ACT="${CONV_ACTIVATION:-${ACTIVATION}}"
EFF_HEAD_ACT="${HEAD_ACTIVATION:-${ACTIVATION}}"
EFF_ARCH_LABEL="all (7 presets)"
if [[ "${#ARCH_LIST[@]}" -gt 0 ]]; then
    EFF_ARCH_LABEL="${ARCH_LIST[*]}"
fi
EFF_VERIFY_LABEL="top-${VERIFY_TOP_K}"
if [[ "${VERIFY_ALL}" == "1" ]]; then
    EFF_VERIFY_LABEL="all screened"
fi

echo "================================================================="
echo "NeuroLens Architecture Testbench (${ENV_NAME})"
echo "Project Root  : ${PROJECT_ROOT}"
echo "Source Root   : ${SRC_ROOT}"
echo "Arch TB       : ${ARCH_TB}"
echo "Dataset Dir   : ${DATASET_DIR}"
echo "Testing Dir   : ${TESTING_DIR}"
echo "CPU Workers   : ${NUM_CPUS}"
echo "GPU Visible   : ${GPU_AVAILABLE} (XLA=${USE_XLA})"
echo "Architectures : ${EFF_ARCH_LABEL} | Verify: ${EFF_VERIFY_LABEL}"
echo "Activations   : conv=${EFF_CONV_ACT}, head=${EFF_HEAD_ACT} | Conv bias: $([[ "${NO_CONV_BIAS}" == "1" ]] && echo False || echo True)"
echo "Preprocessing : denoise=${DENOISE}, norm=${INTENSITY_NORM}, contrast=${CONTRAST}, edge=${EDGE_FILTER}, feat=${FEATURE_CHANNELS}"
echo "Epochs/Batch  : ${EPOCHS} / ${BATCH_SIZE} | Patience: ${PATIENCE} | Aug: ${AUG_COPIES} (${AUG_PRESET})"
echo "Seeds         : ${SEEDS[*]}"
echo "Speed         : mixed_precision=${MIXED_PRECISION}, xla_step=${XLA_STEP}"
echo "Results Dir   : ${RESULTS_DIR}"
echo "================================================================="

# ==============================================================================
# Run neurolens.evaluation.ArchitectureTestbench
# ==============================================================================
ARCH_RAW_ARGS=(
    --dataset "${DATASET_DIR}"
    --output "${ARCH_METRICS}"
    --epoch-output "${ARCH_EPOCHS}"
    --stats-output "${ARCH_STATS}"
    --work-dir "${ARCH_WORK}"
    --val-total "${VAL_TOTAL}"
    --input-size "${INPUT_SIZE}"
    --aug-copies "${AUG_COPIES}"
    --aug-preset "${AUG_PRESET}"
    --denoise "${DENOISE}"
    --intensity-norm "${INTENSITY_NORM}"
    --contrast "${CONTRAST}"
    --edge-filter "${EDGE_FILTER}"
    --feature-channels "${FEATURE_CHANNELS}"
    --activation "${ACTIVATION}"
    --epochs "${EPOCHS}"
    --batch-size "${BATCH_SIZE}"
    --lr "${LR}"
    --weight-decay "${WEIGHT_DECAY}"
    --dropout "${DROPOUT}"
    --patience "${PATIENCE}"
    --ema-alpha "${EMA_ALPHA}"
    --seeds "${SEEDS[@]}"
    --workers "${NUM_CPUS}"
    --verbose "${VERBOSE}"
)

if [[ "${ALL_DATA}" == "1" ]]; then
    ARCH_RAW_ARGS+=(--all-data)
else
    ARCH_RAW_ARGS+=(--train-per-class "${TRAIN_PER_CLASS}")
fi
[[ "${CROP_TO_BRAIN}" == "1" ]] && ARCH_RAW_ARGS+=(--crop-to-brain)
[[ "${N4_BIAS}" == "1" ]] && ARCH_RAW_ARGS+=(--n4-bias)
[[ "${FOREGROUND_ZSCORE}" == "1" ]] && ARCH_RAW_ARGS+=(--foreground-zscore)
[[ -n "${CONV_ACTIVATION}" ]] && ARCH_RAW_ARGS+=(--conv-activation "${CONV_ACTIVATION}")
[[ -n "${HEAD_ACTIVATION}" ]] && ARCH_RAW_ARGS+=(--head-activation "${HEAD_ACTIVATION}")
[[ "${NO_CONV_BIAS}" == "1" ]] && ARCH_RAW_ARGS+=(--no-conv-bias)
if [[ "${#ARCH_LIST[@]}" -gt 0 ]]; then
    ARCH_RAW_ARGS+=(--architectures "${ARCH_LIST[@]}")
fi
if [[ "${VERIFY_ALL}" == "1" ]]; then
    ARCH_RAW_ARGS+=(--verify-all)
else
    ARCH_RAW_ARGS+=(--verify-top-k "${VERIFY_TOP_K}")
fi
[[ "${FRESH}" == "1" ]] && ARCH_RAW_ARGS+=(--fresh)
[[ "${MIXED_PRECISION}" == "1" ]] && ARCH_RAW_ARGS+=(--mixed-precision)
[[ "${XLA_STEP}" == "1" ]] && ARCH_RAW_ARGS+=(--xla)

echo
echo "[1/1] Running neurolens.evaluation.ArchitectureTestbench (${ARCH_TB})..."
mapfile -t ARCH_ARGS < <(filter_supported_args "${ARCH_TB}" "${ARCH_RAW_ARGS[@]}")
(
    cd "${SRC_ROOT}"
    "${PYTHON_CMD[@]}" -m neurolens.evaluation.ArchitectureTestbench "${ARCH_ARGS[@]}"
)

echo
echo "================================================================="
echo "Architecture testbench completed successfully on ${ENV_NAME}."
echo "Config snapshot : ${CONFIG_SNAPSHOT}"
echo "Metrics CSV     : ${ARCH_METRICS}"
echo "Epochs CSV      : ${ARCH_EPOCHS}"
echo "Stats CSV       : ${ARCH_STATS}"
echo "Run artifacts   : ${ARCH_WORK}"
echo "================================================================="