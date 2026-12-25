#!/usr/bin/env bash
set -Eeuo pipefail

# ==============================================================================
# NeuroLens training / testbench launcher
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

FILTER_TB="$(resolve_script "${FILTER_TB:-Testbench.py}")"
PLOT_FILTER_TB="$(resolve_script "${PLOT_FILTER_TB:-plot_testbench.py}")"
ACT_TB="$(resolve_script "${ACT_TB:-ActivationTestbench.py}")"
PLOT_ACT_TB="$(resolve_script "${PLOT_ACT_TB:-plot_activation_testbench.py}")"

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

# PYTHON_BIN is normally a single executable path. Allow the common 'py -3'
# Windows launcher without using eval.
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

# Prefer physical cores for compute thread pools; use logical CPUs for data
# loader workers. Fall back cleanly when lscpu is unavailable (e.g. Colab).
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

# Do not force cuda_malloc_async or TF32: availability and numerical/performance
# trade-offs vary by TensorFlow, CUDA and GPU version. Users may opt in by
# exporting TF_GPU_ALLOCATOR or NVIDIA_TF32_OVERRIDE themselves.
USE_XLA="${USE_XLA:-1}"
if [[ "${USE_XLA}" == "1" ]]; then
    export TF_XLA_FLAGS="${TF_XLA_FLAGS:---tf_xla_auto_jit=2 --tf_xla_cpu_global_jit}"
fi

# PYTHONPATH uses a different separator on native Windows than POSIX shells.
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

            # Keep the sudo ticket alive for long testbench runs so cleanup can
            # restore the original governor without another password prompt.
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
BATCH_SIZE="${BATCH_SIZE:-64}"
EPOCHS="${EPOCHS:-60}"
PATIENCE="${PATIENCE:-10}"
WARMUP_EPOCHS="${WARMUP_EPOCHS:-10}"
LR="${LR:-0.001}"
WEIGHT_DECAY="${WEIGHT_DECAY:-0.0001}"
DROPOUT="${DROPOUT:-0.25}"
DECOUPLED_DECAY="${DECOUPLED_DECAY:-True}"
EMA_ALPHA="${EMA_ALPHA:-0.4}"
USE_CLASS_WEIGHTS="${USE_CLASS_WEIGHTS:-False}"
COSINE_DECAY_ALPHA="${COSINE_DECAY_ALPHA:-0.01}"
L2_REG="${L2_REG:-0.0}"
CLIPNORM="${CLIPNORM:-1.0}"
AUG_COPIES="${AUG_COPIES:-8}"
SHUFFLE_BUFFER="${SHUFFLE_BUFFER:-4480}"
INPUT_SIZE="${INPUT_SIZE:-128}"
VAL_TOTAL="${VAL_TOTAL:-1120}"
SEEDS_CSV="${SEEDS:-42,100,2026}"
SEEDS_CSV="${SEEDS_CSV// /,}"
IFS=',' read -r -a SEEDS <<< "${SEEDS_CSV}"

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

ENFORCE_UNIFORM_PREPROCESSING="${ENFORCE_UNIFORM_PREPROCESSING:-0}"
STRICT_CONFIG_CHECK="${STRICT_CONFIG_CHECK:-1}"

FILTER_METRICS="${RESULTS_DIR}/testbench_filters_metrics.csv"
FILTER_EPOCHS="${RESULTS_DIR}/testbench_filters_epochs.csv"
FILTER_STATS="${RESULTS_DIR}/statistical_comparison.csv"
FILTER_WORK="${RESULTS_DIR}/testbench_filter_runs"
FILTER_PLOTS="${RESULTS_DIR}/plots_filters"

ACT_METRICS="${RESULTS_DIR}/testbench_activations_metrics.csv"
ACT_EPOCHS="${RESULTS_DIR}/testbench_activations_epochs.csv"
ACT_STATS="${RESULTS_DIR}/activation_statistical_comparison.csv"
ACT_WORK="${RESULTS_DIR}/testbench_activation_runs"
ACT_PLOTS="${RESULTS_DIR}/plots_activations"
CONFIG_SNAPSHOT="${RESULTS_DIR}/effective_config.json"

mkdir -p "${RESULTS_DIR}" "${FILTER_PLOTS}" "${ACT_PLOTS}"

if [[ ! -d "${TESTING_DIR}" ]]; then
    echo "[ERROR] Testing directory not found: ${TESTING_DIR}" >&2
    echo "        Override with: TESTING_DIR=/path/to/Testing DATASET_DIR=/path/to/images ./run_neurolens_suite.sh" >&2
    exit 1
fi

# ==============================================================================
# Configuration contract audit
#
# Audit the APIs this launcher actually executes. The two testbenches implement
# their own training loops and do NOT use controller.TrainingConfig.
# ==============================================================================
SEEDS_CSV_FOR_AUDIT="$(IFS=,; echo "${SEEDS[*]}")"
PYTHONPATH="${SRC_ROOT}" \
AUDIT_SEEDS="${SEEDS_CSV_FOR_AUDIT}" \
AUDIT_SNAPSHOT="${CONFIG_SNAPSHOT}" \
AUDIT_STRICT="${STRICT_CONFIG_CHECK}" \
AUDIT_VAL_TOTAL="${VAL_TOTAL}" \
AUDIT_BATCH_SIZE="${BATCH_SIZE}" \
AUDIT_EPOCHS="${EPOCHS}" \
AUDIT_PATIENCE="${PATIENCE}" \
AUDIT_LR="${LR}" \
AUDIT_WEIGHT_DECAY="${WEIGHT_DECAY}" \
AUDIT_DROPOUT="${DROPOUT}" \
AUDIT_EMA_ALPHA="${EMA_ALPHA}" \
AUDIT_AUG_COPIES="${AUG_COPIES}" \
AUDIT_INPUT_SIZE="${INPUT_SIZE}" \
"${PYTHON_CMD[@]}" - <<'PY_AUDIT'
import inspect
import json
import os
import sys

errors = []
config_info = {}
expected_ema = float(os.environ["AUDIT_EMA_ALPHA"])

try:
    # Import the classes used by the actual four-stage launcher.
    from neurolens.evaluation.Testbench import Testbench
    from neurolens.evaluation.ActivationTestbench import ActivationTestbench

    testbenches = {
        "filter_testbench": Testbench,
        "activation_testbench": ActivationTestbench,
    }

    # Common constructor arguments configured by this launcher.
    required_parameters = [
        "dataset_path",
        "val_total",
        "all_data",
        "input_size",
        "aug_copies",
        "epochs",
        "batch_size",
        "learning_rate",
        "weight_decay",
        "dropout_rate",
        "patience",
        "ema_alpha",
        "seeds",
        "num_workers",
        "resume",
        "verbose",
    ]

    for label, cls in testbenches.items():
        parameters = inspect.signature(cls.__init__).parameters
        missing = [name for name in required_parameters if name not in parameters]
        if missing:
            errors.append(f"{label} missing constructor parameters: {missing}")

        ema_default = (
            parameters["ema_alpha"].default
            if "ema_alpha" in parameters else None
        )
        if ema_default != expected_ema:
            errors.append(
                f"{label}.ema_alpha default is {ema_default}, expected {expected_ema}"
            )

        config_info[label] = {
            "class": f"{cls.__module__}.{cls.__name__}",
            "constructor_parameters": [
                name for name in parameters if name != "self"
            ],
            "ema_alpha_default": ema_default,
        }

except Exception as exc:
    errors.append(f"Testbench interface audit failed: {exc!r}")

seeds = [
    int(value) for value in os.environ["AUDIT_SEEDS"].split(",")
    if value.strip()
]

spec = {
    "dataset_mode": "all_data",
    "val_total": int(os.environ["AUDIT_VAL_TOTAL"]),
    "batch_size": int(os.environ["AUDIT_BATCH_SIZE"]),
    "epochs": int(os.environ["AUDIT_EPOCHS"]),
    "patience": int(os.environ["AUDIT_PATIENCE"]),
    "optimizer": "AdamW (implemented inside the testbenches)",
    "learning_rate": float(os.environ["AUDIT_LR"]),
    "weight_decay": float(os.environ["AUDIT_WEIGHT_DECAY"]),
    "dropout_rate": float(os.environ["AUDIT_DROPOUT"]),
    "ema_alpha": expected_ema,
    "aug_copies": int(os.environ["AUDIT_AUG_COPIES"]),
    "input_size": int(os.environ["AUDIT_INPUT_SIZE"]),
    "seeds": seeds,
    "testbench_interfaces": config_info,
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
    print("[CONFIG] Filter and activation testbench interfaces validated successfully.")
PY_AUDIT

# ==============================================================================
# CLI compatibility helper
# Retains only options explicitly advertised by each testbench's --help output.
# Multi-value options (e.g. --seeds 42 100 2026) are kept together.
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
                # Discard associated value(s) up to the next option.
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
echo "================================================================="
echo "NeuroLens Sequential Testbench Suite (${ENV_NAME})"
echo "Project Root : ${PROJECT_ROOT}"
echo "Source Root  : ${SRC_ROOT}"
echo "Filter TB    : ${FILTER_TB}"
echo "Act TB       : ${ACT_TB}"
echo "Dataset Dir  : ${DATASET_DIR}"
echo "Testing Dir  : ${TESTING_DIR}"
echo "CPU Workers  : ${NUM_CPUS}"
echo "GPU Visible  : ${GPU_AVAILABLE} (XLA=${USE_XLA})"
echo "Epochs/Batch : ${EPOCHS} / ${BATCH_SIZE} | Patience: ${PATIENCE}"
echo "Aug Copies   : ${AUG_COPIES} | Dropout: ${DROPOUT}"
echo "Results Dir  : ${RESULTS_DIR}"
echo "================================================================="

# ==============================================================================
# 1. Filter ablation & combination testbench
# ==============================================================================
echo
echo "[1/4] Running neurolens.evaluation.Testbench (${FILTER_TB})..."
mapfile -t FILTER_ARGS < <(filter_supported_args "${FILTER_TB}" \
    --dataset "${DATASET_DIR}" \
    --output "${FILTER_METRICS}" \
    --epoch-output "${FILTER_EPOCHS}" \
    --stats-output "${FILTER_STATS}" \
    --work-dir "${FILTER_WORK}" \
    --all-data \
    --val-total "${VAL_TOTAL}" \
    --input-size "${INPUT_SIZE}" \
    --aug-copies "${AUG_COPIES}" \
    --aug-preset "mri_full" \
    --crop-to-brain \
    --n4-bias \
    --foreground-zscore \
    --epochs "${EPOCHS}" \
    --batch-size "${BATCH_SIZE}" \
    --lr "${LR}" \
    --weight-decay "${WEIGHT_DECAY}" \
    --dropout "${DROPOUT}" \
    --patience "${PATIENCE}" \
    --verify-top-k 4 \
    --seeds "${SEEDS[@]}" \
    --workers "${NUM_CPUS}" \
    --verbose 1)
(
    cd "${SRC_ROOT}"
    "${PYTHON_CMD[@]}" -m neurolens.evaluation.Testbench "${FILTER_ARGS[@]}"
)

# ==============================================================================
# 2. Plot filter testbench results
# ==============================================================================
echo
echo "[2/4] Running neurolens.plot_testbench (${PLOT_FILTER_TB})..."
mapfile -t PLOT_FILTER_ARGS < <(filter_supported_args "${PLOT_FILTER_TB}" \
    --metrics "${FILTER_METRICS}" \
    --epochs "${FILTER_EPOCHS}" \
    --stats "${FILTER_STATS}" \
    --dataset "${DATASET_DIR}" \
    --output-dir "${FILTER_PLOTS}")
(
    cd "${SRC_ROOT}"
    "${PYTHON_CMD[@]}" -m neurolens.plot_testbench "${PLOT_FILTER_ARGS[@]}"
)

# ==============================================================================
# 3. Activation & combination testbench
# ==============================================================================
echo
echo "[3/4] Running neurolens.evaluation.ActivationTestbench (${ACT_TB})..."
ACT_RAW_ARGS=(
    --dataset "${DATASET_DIR}"
    --output "${ACT_METRICS}"
    --epoch-output "${ACT_EPOCHS}"
    --stats-output "${ACT_STATS}"
    --work-dir "${ACT_WORK}"
    --all-data
    --val-total "${VAL_TOTAL}"
    --input-size "${INPUT_SIZE}"
    --aug-copies "${AUG_COPIES}"
    --epochs "${EPOCHS}"
    --batch-size "${BATCH_SIZE}"
    --lr "${LR}"
    --weight-decay "${WEIGHT_DECAY}"
    --dropout "${DROPOUT}"
    --patience "${PATIENCE}"
    --combo-top-k 11
    --full-grid
    --seeds "${SEEDS[@]}"
    --workers "${NUM_CPUS}"
    --verbose 1
)
if [[ "${ENFORCE_UNIFORM_PREPROCESSING}" == "1" ]]; then
    ACT_RAW_ARGS+=(--crop-to-brain --n4-bias --foreground-zscore)
fi
mapfile -t ACT_ARGS < <(filter_supported_args "${ACT_TB}" "${ACT_RAW_ARGS[@]}")
(
    cd "${SRC_ROOT}"
    "${PYTHON_CMD[@]}" -m neurolens.evaluation.ActivationTestbench "${ACT_ARGS[@]}"
)

# ==============================================================================
# 4. Plot activation testbench results
# ==============================================================================
echo
echo "[4/4] Running neurolens.plot_activation_testbench (${PLOT_ACT_TB})..."
mapfile -t PLOT_ACT_ARGS < <(filter_supported_args "${PLOT_ACT_TB}" \
    --metrics "${ACT_METRICS}" \
    --epochs "${ACT_EPOCHS}" \
    --stats "${ACT_STATS}" \
    --work-dir "${ACT_WORK}" \
    --out-dir "${ACT_PLOTS}" \
    --dataset "${DATASET_DIR}" \
    --seed "${SEEDS[0]}" \
    --dropout "${DROPOUT}")
(
    cd "${SRC_ROOT}"
    "${PYTHON_CMD[@]}" -m neurolens.plot_activation_testbench "${PLOT_ACT_ARGS[@]}"
)

# Results are created as the invoking user; no recursive chown is needed.
echo
echo "================================================================="
echo "All 4 jobs completed successfully on ${ENV_NAME}."
echo "Config snapshot  : ${CONFIG_SNAPSHOT}"
echo "Filter plots     : ${FILTER_PLOTS}"
echo "Activation plots : ${ACT_PLOTS}"
echo "================================================================="