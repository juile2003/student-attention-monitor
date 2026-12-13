#!/usr/bin/env bash
set -euo pipefail

# Cross-platform setup & repair script for macOS and Linux (uv-first, pip fallback)
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

echo "=================================================="
echo " AI Student Attention Monitoring System - Setup"
echo "=================================================="

RUN_TESTS=false
FORCE_FIX=false
for arg in "$@"; do
    case "$arg" in
        --test|test)
            RUN_TESTS=true
            ;;
        --fix|--reinstall)
            FORCE_FIX=true
            ;;
        -h|--help)
            echo "Usage: ./setup.sh [--test] [--fix]"
            echo "  --test   Run pytest verification after setup"
            echo "  --fix    Recreate .venv cleanly and resync dependencies"
            exit 0
            ;;
    esac
done

refresh_uv_path() {
    for dir in "$HOME/.local/bin" "$HOME/.cargo/bin" "/opt/homebrew/bin" "/usr/local/bin"; do
        if [ -d "$dir" ] && [[ ":$PATH:" != *":$dir:"* ]]; then
            export PATH="$dir:$PATH"
        fi
    done
}

install_uv_if_missing() {
    refresh_uv_path
    if command -v uv >/dev/null 2>&1; then
        return 0
    fi

    echo "[0/4] 'uv' not found. Installing uv automatically..."
    if command -v curl >/dev/null 2>&1; then
        curl -LsSf https://astral.sh/uv/install.sh | sh || true
    elif command -v wget >/dev/null 2>&1; then
        wget -qO- https://astral.sh/uv/install.sh | sh || true
    elif [ "$(uname -s)" = "Darwin" ] && command -v brew >/dev/null 2>&1; then
        brew install uv || true
    fi

    refresh_uv_path
    if command -v uv >/dev/null 2>&1; then
        echo "Installed $(uv --version)"
        return 0
    fi

    echo "Warning: Could not install 'uv' automatically. Falling back to system Python + pip."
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

verify_core_imports() {
    "$1" -c "import cv2, mediapipe, streamlit, plotly, pandas, sklearn, fpdf; print('All core packages imported successfully.')" >/dev/null 2>&1
}

if install_uv_if_missing; then
    echo "[1/4] Using $(uv --version). Ensuring Python 3.12..."
    if ! uv python find 3.12 >/dev/null 2>&1; then
        uv python install 3.12
    fi

    NEED_NEW_VENV=false
    if [ "$FORCE_FIX" = true ] || [ ! -x ".venv/bin/python" ]; then
        NEED_NEW_VENV=true
    else
        VENV_PY_VER="$(".venv/bin/python" -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")' 2>/dev/null || true)"
        if [ "$VENV_PY_VER" != "3.12" ]; then
            echo "Detected .venv Python '$VENV_PY_VER' (expected 3.12). Recreating .venv..."
            NEED_NEW_VENV=true
        fi
    fi

    if [ "$NEED_NEW_VENV" = true ]; then
        uv venv --python 3.12 --clear .venv
    fi

    echo "[2/4] Syncing project dependencies with uv..."
    if ! uv sync --frozen; then
        if ! uv sync; then
            if [ -x ".venv/bin/python" ] && verify_core_imports ".venv/bin/python"; then
                echo "Warning: 'uv sync' failed (possibly offline), but existing .venv core imports pass. Continuing..."
            else
                echo "Error: 'uv sync' failed and .venv is incomplete." >&2
                exit 1
            fi
        fi
    fi
else
    PYTHON_BIN="$(find_compatible_python || true)"
    if [ -z "$PYTHON_BIN" ]; then
        echo "Error: Neither 'uv' nor Python 3.11+ was found. Please install 'uv' or Python 3.12." >&2
        exit 1
    fi
    PY_VER="$("$PYTHON_BIN" -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")')"
    echo "[1/4] Using $PYTHON_BIN (Python $PY_VER)..."
    if [ "$PY_VER" = "3.14" ] || [ "$PY_VER" = "3.15" ]; then
        echo "Warning: MediaPipe may lack prebuilt wheels for Python $PY_VER. Python 3.11 or 3.12 is recommended."
    fi

    if [ "$FORCE_FIX" = true ] && [ -d ".venv" ]; then
        rm -rf ".venv"
    fi
    if [ ! -x ".venv/bin/python" ]; then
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
    if command -v uv >/dev/null 2>&1; then
        uv run --no-sync pytest -v
    else
        .venv/bin/pytest -v
    fi
fi

echo ""
echo "Setup complete! Start the dashboard with:"
echo "  ./run.sh"
