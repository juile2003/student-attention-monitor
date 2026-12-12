#!/usr/bin/env bash
set -euo pipefail

# Cross-platform setup script for macOS and Linux
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

echo "=================================================="
echo " AI Student Attention Monitoring System - Setup"
echo "=================================================="

RUN_TESTS=false
for arg in "$@"; do
    case "$arg" in
        --test)
            RUN_TESTS=true
            ;;
        -h|--help)
            echo "Usage: ./setup.sh [--test]"
            echo "  --test   Run pytest verification after setup"
            exit 0
            ;;
    esac
done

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

if command -v uv >/dev/null 2>&1; then
    echo "[1/4] Detected 'uv'. Syncing Python 3.12 environment..."
    if [ ! -d ".venv" ]; then
        uv venv --python 3.12 .venv || uv venv .venv
    fi
    uv sync
else
    PYTHON_BIN="$(find_compatible_python || true)"
    if [ -z "$PYTHON_BIN" ]; then
        echo "Error: Python 3.11+ was not found. Please install Python 3.11 or 3.12." >&2
        exit 1
    fi
    PY_VER="$("$PYTHON_BIN" -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")')"
    echo "[1/4] Using $PYTHON_BIN (Python $PY_VER)..."
    if [ "$PY_VER" = "3.14" ] || [ "$PY_VER" = "3.15" ]; then
        echo "Warning: MediaPipe may lack prebuilt wheels for Python $PY_VER. Python 3.11 or 3.12 is recommended."
    fi

    if [ ! -d ".venv" ]; then
        "$PYTHON_BIN" -m venv .venv
    fi
    echo "[2/4] Upgrading pip and installing dependencies..."
    .venv/bin/python -m pip install --upgrade pip
    .venv/bin/pip install -r requirements.txt
fi

echo "[3/4] Checking MediaPipe FaceLandmarker model asset..."
export MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/matplotlib_cache}"
mkdir -p "$MPLCONFIGDIR"
.venv/bin/python -c "from detection.face_detection import ensure_face_landmarker_model; path = ensure_face_landmarker_model(); print('Model ready:', path)"

echo "[4/4] Verifying core imports..."
.venv/bin/python -c "import cv2, mediapipe, streamlit, plotly, pandas, sklearn, fpdf; print('All core packages imported successfully.')"

if [ "$RUN_TESTS" = true ]; then
    echo "Running pytest verification..."
    .venv/bin/pytest -v
fi

echo ""
echo "Setup complete! Start the dashboard with:"
echo "  ./run.sh"
