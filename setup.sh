#!/usr/bin/env bash
set -euo pipefail

# Cross-platform uv-first setup script for macOS and Linux
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"

echo "=================================================="
echo " AI Student Attention Monitoring System - uv Setup"
echo "=================================================="

RUN_TESTS=false
for arg in "$@"; do
    case "$arg" in
        --test|test)
            RUN_TESTS=true
            ;;
        -h|--help)
            echo "Usage: ./setup.sh [--test]"
            echo "  --test   Run pytest verification after setup"
            exit 0
            ;;
        *)
            echo "Unknown option: $arg" >&2
            exit 1
            ;;
    esac
done

install_uv() {
    echo "[1/4] 'uv' not found. Installing uv..."
    if command -v curl >/dev/null 2>&1; then
        curl -LsSf https://astral.sh/uv/install.sh | sh && return 0
    elif command -v wget >/dev/null 2>&1; then
        wget -qO- https://astral.sh/uv/install.sh | sh && return 0
    fi
    if command -v brew >/dev/null 2>&1; then
        brew install uv && return 0
    fi
    return 1
}

find_compatible_python() {
    for candidate in python3.12 python3.11 python3.13 python3; do
        if command -v "$candidate" >/dev/null 2>&1; then
            local ver
            ver="$("$candidate" -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")' 2>/dev/null || true)"
            case "$ver" in
                3.11|3.12|3.13)
                    echo "$candidate"
                    return 0
                    ;;
            esac
        fi
    done
    if command -v python3 >/dev/null 2>&1; then
        echo "python3"
        return 0
    fi
    return 1
}

if ! command -v uv >/dev/null 2>&1; then
    install_uv || true
    export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"
fi

USE_UV=false
if command -v uv >/dev/null 2>&1; then
    USE_UV=true
    echo "[1/4] Using uv ($(uv --version)). Ensuring Python 3.12 and syncing .venv..."
    uv python install 3.12 >/dev/null 2>&1 || true
    if [ -f "uv.lock" ]; then
        uv sync --locked --python 3.12 || uv sync --python 3.12
    else
        uv sync --python 3.12
    fi
else
    echo "Warning: Could not install 'uv'. Falling back to venv + pip..."
    PYTHON_BIN="$(find_compatible_python || true)"
    if [ -z "$PYTHON_BIN" ]; then
        echo "Error: Python 3.12+ was not found and uv could not be installed." >&2
        exit 1
    fi
    echo "[1/4] Using $PYTHON_BIN to create .venv..."
    if [ ! -d ".venv" ]; then
        "$PYTHON_BIN" -m venv .venv
    fi
    echo "[2/4] Upgrading pip and installing dependencies..."
    .venv/bin/python -m pip install --upgrade pip
    .venv/bin/pip install -r requirements.txt
fi

export MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/matplotlib_cache}"
mkdir -p "$MPLCONFIGDIR"

echo "[2/4] Checking MediaPipe FaceLandmarker model asset..."
if [ "$USE_UV" = true ]; then
    uv run --no-sync python -c "from detection.face_detection import ensure_face_landmarker_model; print('Model ready:', ensure_face_landmarker_model())"
else
    .venv/bin/python -c "from detection.face_detection import ensure_face_landmarker_model; print('Model ready:', ensure_face_landmarker_model())"
fi

echo "[3/4] Verifying core imports (OpenCV, MediaPipe, NumPy 2+, PyArrow, Streamlit)..."
if [ "$USE_UV" = true ]; then
    uv run --no-sync python -c "import cv2, mediapipe, numpy, pyarrow, streamlit, plotly, pandas, sklearn, fpdf; print('All core packages imported successfully.')"
else
    .venv/bin/python -c "import cv2, mediapipe, numpy, pyarrow, streamlit, plotly, pandas, sklearn, fpdf; print('All core packages imported successfully.')"
fi

if [ "$RUN_TESTS" = true ]; then
    echo "[4/4] Running pytest verification..."
    if [ "$USE_UV" = true ]; then
        uv run --no-sync pytest -v
    else
        .venv/bin/pytest -v
    fi
else
    echo "[4/4] Skipping pytest (pass --test to run tests)."
fi

echo ""
echo "Setup complete! Start the dashboard with:"
if [ "$USE_UV" = true ]; then
    echo "  ./run.sh   (or: uv run streamlit run app.py)"
else
    echo "  ./run.sh"
fi
