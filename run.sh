#!/usr/bin/env bash
set -euo pipefail

# One-command setup, repair, and launcher script for macOS and Linux
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

PORT="8501"
RUN_TESTS=false
HEADLESS=false
FORCE_FIX=false

while [ $# -gt 0 ]; do
    case "$1" in
        --test|test)
            RUN_TESTS=true
            shift
            ;;
        --headless)
            HEADLESS=true
            shift
            ;;
        --fix|--setup|--reinstall)
            FORCE_FIX=true
            shift
            ;;
        --port)
            PORT="${2:-8501}"
            shift 2
            ;;
        -h|--help)
            echo "Usage: ./run.sh [--test] [--fix] [--port 8501] [--headless]"
            echo "  --test       Run unit tests instead of launching the dashboard"
            echo "  --fix        Force full uv/venv/dependency repair before running"
            echo "  --port PORT  Streamlit server port (default: 8501)"
            echo "  --headless   Run Streamlit in headless mode (no browser auto-open)"
            exit 0
            ;;
        *)
            echo "Unknown option: $1" >&2
            exit 1
            ;;
    esac
done

for dir in "$HOME/.local/bin" "$HOME/.cargo/bin" "/opt/homebrew/bin" "/usr/local/bin"; do
    if [ -d "$dir" ] && [[ ":$PATH:" != *":$dir:"* ]]; then
        export PATH="$dir:$PATH"
    fi
done

export MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/matplotlib_cache}"
mkdir -p "$MPLCONFIGDIR"

NEED_SETUP=false
if [ "$FORCE_FIX" = true ]; then
    NEED_SETUP=true
elif ! command -v uv >/dev/null 2>&1; then
    NEED_SETUP=true
elif [ ! -x ".venv/bin/python" ]; then
    NEED_SETUP=true
elif ! .venv/bin/python -c "import cv2, mediapipe, streamlit, plotly, pandas, sklearn, fpdf" >/dev/null 2>&1; then
    NEED_SETUP=true
elif ! uv sync --frozen --check >/dev/null 2>&1; then
    # Only auto-resync if online/syncable; setup.sh safely falls back if offline with valid .venv
    NEED_SETUP=true
fi

if [ "$NEED_SETUP" = true ]; then
    if [ "$FORCE_FIX" = true ]; then
        bash "$SCRIPT_DIR/setup.sh" --fix
    else
        bash "$SCRIPT_DIR/setup.sh"
    fi
    # Refresh PATH in case setup.sh just installed uv
    for dir in "$HOME/.local/bin" "$HOME/.cargo/bin" "/opt/homebrew/bin" "/usr/local/bin"; do
        if [ -d "$dir" ] && [[ ":$PATH:" != *":$dir:"* ]]; then
            export PATH="$dir:$PATH"
        fi
    done
fi

if [ "$RUN_TESTS" = true ]; then
    echo "Running pytest..."
    if command -v uv >/dev/null 2>&1; then
        exec uv run --no-sync pytest -v
    fi
    exec .venv/bin/pytest -v
fi

echo "Starting AI Student Attention Monitoring System on http://localhost:$PORT ..."
STREAMLIT_ARGS=("run" "app.py" "--server.port" "$PORT")
if [ "$HEADLESS" = true ]; then
    STREAMLIT_ARGS+=("--server.headless" "true")
fi

if command -v uv >/dev/null 2>&1; then
    exec uv run --no-sync python -m streamlit "${STREAMLIT_ARGS[@]}"
fi
exec .venv/bin/python -m streamlit "${STREAMLIT_ARGS[@]}"
