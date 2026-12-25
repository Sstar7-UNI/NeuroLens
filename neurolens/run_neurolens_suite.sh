#!/usr/bin/env bash
set -euo pipefail

# ==============================================================================
# Environment Detection: Google Colab vs. Windows vs. Local Linux
# ==============================================================================
IS_COLAB=0
IS_WINDOWS=0
IS_WSL=0

if [[ -n "${COLAB_RELEASE_TAG:-}" ]] || [[ -d "/content" && -n "${COLAB_GPU:-}${GCS_READ_CACHE_BLOCK_SIZE_MB:-}" ]]; then
    IS_COLAB=1
    ENV_NAME="Google Colab"
elif [[ "${OSTYPE:-}" == msys* || "${OSTYPE:-}" == cygwin* || "${OSTYPE:-}" == win32* || -n "${MSYSTEM:-}" ]]; then
    IS_WINDOWS=1
    ENV_NAME="Windows ($(uname -s))"
elif [[ -f /proc/version ]] && grep -qiE "microsoft|wsl" /proc/version 2>/dev/null; then
    IS_WSL=1
    ENV_NAME="Windows (WSL)"
else
    ENV_NAME="Local Linux"
fi

if [[ "${IS_COLAB}" -eq 1 ]]; then
    DEFAULT_PROJECT_ROOT="/content/NeuroLens"
    [[ ! -d "${DEFAULT_PROJECT_ROOT}" ]] && DEFAULT_PROJECT_ROOT="$(pwd)"
elif [[ "${IS_WINDOWS}" -eq 1 ]]; then
    DEFAULT_PROJECT_ROOT="$(pwd)"
    if [[ -d "${USERPROFILE:-}/PycharmProjects/NeuroLens" ]]; then
        DEFAULT_PROJECT_ROOT="${USERPROFILE}/PycharmProjects/NeuroLens"
    fi
else
    DEFAULT_PROJECT_ROOT="/home/marius/PycharmProjects/NeuroLens"
    [[ ! -d "${DEFAULT_PROJECT_ROOT}" ]] && DEFAULT_PROJECT_ROOT="$(pwd)"
fi

# ==============================================================================
# Paths & Generalization
# ==============================================================================
PROJECT_ROOT="${PROJECT_ROOT:-${DEFAULT_PROJECT_ROOT}}"
DATASET_DIR="${DATASET_DIR:-${PROJECT_ROOT}/neurolens/data/images}"
TESTING_DIR="${TESTING_DIR:-${DATASET_DIR}/Testing}"
RESULTS_DIR="${RESULTS_DIR:-${PROJECT_ROOT}/results}"

FILTER_TB="${FILTER_TB:-Testbench_2.py}"
PLOT_FILTER_TB="${PLOT_FILTER_TB:-plot_testbench.py}"
ACT_TB="${ACT_TB:-ActivationTestbench_2.py}"
PLOT_ACT_TB="${PLOT_ACT_TB:-plot_activation_testbench.py}"

if [[ -z "${PYTHON_BIN:-}" ]]; then
    if [[ "${IS_WINDOWS}" -eq 1 ]] && command -v python >/dev/null 2>&1; then
        PYTHON_BIN="python"
    elif command -v python3 >/dev/null 2>&1; then
        PYTHON_BIN="python3"
    else
        PYTHON_BIN="python"
    fi
fi

# ==============================================================================
# Sudo Helper & State Tracking for Safe Cleanup (Native Linux only)
# ==============================================================================
HAS_SUDO=0
if [[ "${IS_COLAB}" -eq 0 && "${IS_WINDOWS}" -eq 0 && "${IS_WSL}" -eq 0 ]] && command -v sudo >/dev/null 2>&1; then
    if sudo -v; then
        HAS_SUDO=1
        (while true; do sudo -n true; sleep 50; kill -0 "$$" 2>/dev/null || exit; done) &
        SUDO_KEEPALIVE_PID=$!
    else
        echo "[WARN] sudo authentication failed; continuing without privileged tuning." >&2
    fi
fi

ORIG_GOVERNOR=""
ORIG_PERSISTENCE=""
ORIG_SWAPPINESS=""
ORIG_THP=""

cleanup() {
    if [[ -n "${SUDO_KEEPALIVE_PID:-}" ]]; then
        kill "${SUDO_KEEPALIVE_PID}" 2>/dev/null || true
    fi
    if [[ "${HAS_SUDO}" -eq 1 ]]; then
        if [[ -n "${ORIG_GOVERNOR}" ]] && [[ -d /sys/devices/system/cpu/cpu0/cpufreq ]]; then
            for gov in /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor; do
                [[ -w "$gov" || -e "$gov" ]] && echo "${ORIG_GOVERNOR}" | sudo tee "$gov" >/dev/null 2>&1 || true
            done
        fi
        if [[ -n "${ORIG_SWAPPINESS}" ]]; then
            sudo sysctl -w "vm.swappiness=${ORIG_SWAPPINESS}" >/dev/null 2>&1 || true
        fi
        if [[ -n "${ORIG_THP}" ]] && [[ -f /sys/kernel/mm/transparent_hugepage/enabled ]]; then
            echo "${ORIG_THP}" | sudo tee /sys/kernel/mm/transparent_hugepage/enabled >/dev/null 2>&1 || true
        fi
        if command -v nvidia-smi >/dev/null 2>&1 && [[ -n "${ORIG_PERSISTENCE}" ]]; then
            sudo nvidia-smi -rgc >/dev/null 2>&1 || true
            sudo nvidia-smi -rmc >/dev/null 2>&1 || true
            sudo nvidia-smi -pm "${ORIG_PERSISTENCE}" >/dev/null 2>&1 || true
        fi
    fi
}
trap cleanup EXIT INT TERM

# ==============================================================================
# CPU & GPU Compatibility Checks + Full-Power Tuning
# ==============================================================================
echo "================================================================="
echo "Environment          : ${ENV_NAME}"
echo "Python Binary        : ${PYTHON_BIN}"
echo "Hardware Detection & Compatibility Checks"
echo "================================================================="

if [[ "${IS_WINDOWS}" -eq 1 ]]; then
    NUM_CPUS="${NUMBER_OF_PROCESSORS:-$(nproc --all 2>/dev/null || echo 4)}"
else
    NUM_CPUS="$(nproc --all 2>/dev/null || getconf _NPROCESSORS_ONLN 2>/dev/null || echo 4)"
fi
echo "CPU Threads Detected : ${NUM_CPUS}"

if command -v lscpu >/dev/null 2>&1; then
    lscpu | grep -E "Model name|Thread\(s\)|Core\(s\)|CPU max MHz" || true
elif [[ "${IS_WINDOWS}" -eq 1 ]] && command -v powershell.exe >/dev/null 2>&1; then
    powershell.exe -NoProfile -Command "Get-CimInstance Win32_Processor | Select-Object -ExpandProperty Name" 2>/dev/null || true
fi

if [[ "${HAS_SUDO}" -eq 1 ]]; then
    if [[ -f /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor ]]; then
        ORIG_GOVERNOR="$(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor)"
        if grep -qw "performance" /sys/devices/system/cpu/cpu0/cpufreq/scaling_available_governors 2>/dev/null; then
            echo "[SUDO] Setting CPU scaling_governor -> performance (was: ${ORIG_GOVERNOR})"
            for gov in /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor; do
                echo "performance" | sudo tee "$gov" >/dev/null 2>&1 || true
            done
        fi
    fi
    if command -v cpupower >/dev/null 2>&1; then
        sudo cpupower frequency-set -g performance >/dev/null 2>&1 || true
    fi

    if [[ -f /proc/sys/vm/swappiness ]]; then
        ORIG_SWAPPINESS="$(cat /proc/sys/vm/swappiness)"
        echo "[SUDO] Setting vm.swappiness -> 10 (was: ${ORIG_SWAPPINESS})"
        sudo sysctl -w vm.swappiness=10 >/dev/null 2>&1 || true
    fi
    if [[ -f /sys/kernel/mm/transparent_hugepage/enabled ]]; then
        ORIG_THP="$(sed -n 's/.*\[\([a-z]*\)\].*/\1/p' /sys/kernel/mm/transparent_hugepage/enabled)"
        echo "[SUDO] Setting transparent_hugepage -> always (was: ${ORIG_THP})"
        echo always | sudo tee /sys/kernel/mm/transparent_hugepage/enabled >/dev/null 2>&1 || true
    fi

    ulimit -n 65536 2>/dev/null || true
    ulimit -l unlimited 2>/dev/null || true
elif [[ "${IS_COLAB}" -eq 1 ]]; then
    echo "[COLAB] Skipping host-level sudo/sysctl/governor tuning (managed container)."
elif [[ "${IS_WINDOWS}" -eq 1 || "${IS_WSL}" -eq 1 ]]; then
    echo "[WINDOWS] Skipping Linux sudo/sysctl/governor tuning (use Windows High Performance power plan)."
fi

# GPU Detection & Compatibility Check
GPU_AVAILABLE=0
if command -v nvidia-smi >/dev/null 2>&1; then
    if nvidia-smi >/dev/null 2>&1; then
        GPU_AVAILABLE=1
        echo "NVIDIA GPU Detected:"
        nvidia-smi --query-gpu=name,driver_version,memory.total,power.limit,power.max_limit,compute_cap --format=csv,noheader

        if [[ "${HAS_SUDO}" -eq 1 ]]; then
            ORIG_PERSISTENCE="$(nvidia-smi --query-gpu=persistence_mode --format=csv,noheader | head -n1 | grep -iq 'Enabled' && echo 1 || echo 0)"
            echo "[SUDO] Enabling NVIDIA persistence mode..."
            sudo nvidia-smi -pm 1 >/dev/null 2>&1 || true

            MAX_POWER="$(nvidia-smi --query-gpu=power.max_limit --format=csv,noheader,nounits | head -n1 | tr -d ' ')"
            if [[ -n "${MAX_POWER}" && "${MAX_POWER}" != "[N/A]" && "${MAX_POWER}" != "NotSupported" ]]; then
                echo "[SUDO] Setting GPU power limit -> ${MAX_POWER} W"
                sudo nvidia-smi -pl "${MAX_POWER}" >/dev/null 2>&1 || true
            fi

            MAX_CLOCKS="$(nvidia-smi --query-gpu=clocks.max.memory,clocks.max.graphics --format=csv,noheader,nounits | head -n1 | tr -d ' ')"
            if [[ -n "${MAX_CLOCKS}" ]]; then
                echo "[SUDO] Requesting max GPU clocks (${MAX_CLOCKS})..."
                sudo nvidia-smi -ac "${MAX_CLOCKS}" >/dev/null 2>&1 || true
            fi
        fi
    else
        echo "[WARN] nvidia-smi present but failed to query GPU (check driver/module)." >&2
    fi
else
    echo "[INFO] No nvidia-smi found; checking TensorFlow GPU visibility..."
fi

# ==============================================================================
# Maximize System Resource & Kernel Throughput Environment Variables
# ==============================================================================
export OMP_NUM_THREADS="${NUM_CPUS}"
export OPENBLAS_NUM_THREADS="${NUM_CPUS}"
export MKL_NUM_THREADS="${NUM_CPUS}"
export NUMEXPR_NUM_THREADS="${NUM_CPUS}"
export TF_NUM_INTEROP_THREADS="${NUM_CPUS}"
export TF_NUM_INTRAOP_THREADS="${NUM_CPUS}"

export TF_ENABLE_ONEDNN_OPTS="1"
export TF_FORCE_GPU_ALLOW_GROWTH="false"
export TF_GPU_ALLOCATOR="cuda_malloc_async"
export CUDA_DEVICE_ORDER="PCI_BUS_ID"

# Throughput & fusion optimizations
export TF_CUDNN_USE_AUTOTUNE="1"
export TF_CUDNN_DETERMINISTIC="0"
export NVIDIA_TF32_OVERRIDE="1"
export TF_XLA_FLAGS="--tf_xla_auto_jit=2 --tf_xla_cpu_global_jit"
export TF_GPU_THREAD_MODE="gpu_private"
export TF_GPU_THREAD_COUNT="2"
export TF_CPP_MIN_LOG_LEVEL="2"

if [[ "${IS_WINDOWS}" -eq 1 ]]; then
    export PYTHONPATH="${PROJECT_ROOT}${PYTHONPATH:+;${PYTHONPATH}}"
else
    export PYTHONPATH="${PROJECT_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
fi

# Verify Python + TensorFlow sees CPU/GPU properly
"${PYTHON_BIN}" - <<'PY'
import tensorflow as tf
print(f"TensorFlow Version   : {tf.__version__}")
print(f"CUDA Built           : {tf.test.is_built_with_cuda()}")
gpus = tf.config.list_physical_devices('GPU')
cpus = tf.config.list_physical_devices('CPU')
print(f"TF Visible CPUs      : {len(cpus)}")
print(f"TF Visible GPUs      : {len(gpus)} -> {[g.name for g in gpus]}")
PY

# Wrap Python runs with high CPU & I/O priority when sudo is available
RUN_PREFIX=()
if [[ "${HAS_SUDO}" -eq 1 ]]; then
    RUN_PREFIX=(sudo -E nice -n -10 ionice -c 2 -n 0)
fi

# ==============================================================================
# Experiment Hyperparameters
# ==============================================================================
BATCH_SIZE="${BATCH_SIZE:-64}"   # Override e.g. BATCH_SIZE=128 ./run_neurolens_suite.sh
EPOCHS=60
PATIENCE=10
LR=0.001
WEIGHT_DECAY=0.0001
DROPOUT=0.25
AUG_COPIES=8
INPUT_SIZE=128
VAL_TOTAL=1120                   # 20% of 5600 images (4480 train + 1120 val)
SEEDS=(42 100 2026)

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

mkdir -p "${RESULTS_DIR}" "${FILTER_PLOTS}" "${ACT_PLOTS}"

if [[ ! -d "${TESTING_DIR}" ]]; then
    echo "[ERROR] Testing directory not found: ${TESTING_DIR}" >&2
    echo "Override with: DATASET_DIR=/path/to/images ./run_neurolens_suite.sh" >&2
    exit 1
fi

echo "================================================================="
echo "NeuroLens Sequential Testbench Suite (${ENV_NAME})"
echo "Project Root : ${PROJECT_ROOT}"
echo "Dataset Dir  : ${DATASET_DIR}"
echo "Testing Dir  : ${TESTING_DIR}"
echo "CPU Workers  : ${NUM_CPUS}"
echo "GPU Active   : ${GPU_AVAILABLE}"
echo "Epochs/Batch : ${EPOCHS} / ${BATCH_SIZE} | Patience: ${PATIENCE}"
echo "Aug Copies   : ${AUG_COPIES} | Dropout: ${DROPOUT}"
echo "================================================================="

# ------------------------------------------------------------------------------
# 1. Run Filter Ablation & Combination Testbench (Testbench_2.py)
# ------------------------------------------------------------------------------
echo ""
echo "[1/4] Running ${FILTER_TB}..."
"${RUN_PREFIX[@]}" "${PYTHON_BIN}" "${FILTER_TB}" \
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
    --verbose 1

# ------------------------------------------------------------------------------
# 2. Plot Filter Testbench Results (plot_testbench.py)
# ------------------------------------------------------------------------------
echo ""
echo "[2/4] Running ${PLOT_FILTER_TB}..."
"${RUN_PREFIX[@]}" "${PYTHON_BIN}" "${PLOT_FILTER_TB}" \
    --metrics "${FILTER_METRICS}" \
    --epochs "${FILTER_EPOCHS}" \
    --stats "${FILTER_STATS}" \
    --dataset "${DATASET_DIR}" \
    --output-dir "${FILTER_PLOTS}"

# ------------------------------------------------------------------------------
# 3. Run Activation & Combination Testbench (ActivationTestbench_2.py)
# ------------------------------------------------------------------------------
echo ""
echo "[3/4] Running ${ACT_TB}..."
"${RUN_PREFIX[@]}" "${PYTHON_BIN}" "${ACT_TB}" \
    --dataset "${DATASET_DIR}" \
    --output "${ACT_METRICS}" \
    --epoch-output "${ACT_EPOCHS}" \
    --stats-output "${ACT_STATS}" \
    --work-dir "${ACT_WORK}" \
    --all-data \
    --val-total "${VAL_TOTAL}" \
    --input-size "${INPUT_SIZE}" \
    --aug-copies "${AUG_COPIES}" \
    --epochs "${EPOCHS}" \
    --batch-size "${BATCH_SIZE}" \
    --lr "${LR}" \
    --weight-decay "${WEIGHT_DECAY}" \
    --dropout "${DROPOUT}" \
    --patience "${PATIENCE}" \
    --combo-top-k 11 \
    --full-grid \
    --seeds "${SEEDS[@]}" \
    --workers "${NUM_CPUS}" \
    --verbose 1

# ------------------------------------------------------------------------------
# 4. Plot Activation Testbench Results (plot_activation_testbench.py)
# ------------------------------------------------------------------------------
echo ""
echo "[4/4] Running ${PLOT_ACT_TB}..."
"${RUN_PREFIX[@]}" "${PYTHON_BIN}" "${PLOT_ACT_TB}" \
    --metrics "${ACT_METRICS}" \
    --epochs "${ACT_EPOCHS}" \
    --stats "${ACT_STATS}" \
    --work-dir "${ACT_WORK}" \
    --out-dir "${ACT_PLOTS}" \
    --dataset "${DATASET_DIR}" \
    --seed "${SEEDS[0]}" \
    --dropout "${DROPOUT}"

# Restore ownership of generated results to the invoking user (Native Linux only)
if [[ "${HAS_SUDO}" -eq 1 ]]; then
    sudo chown -R "$(id -un):$(id -gn)" "${RESULTS_DIR}"
fi

echo ""
echo "================================================================="
echo "All 4 jobs completed successfully on ${ENV_NAME}."
echo "Filter plots     : ${FILTER_PLOTS}"
echo "Activation plots : ${ACT_PLOTS}"
echo "================================================================="