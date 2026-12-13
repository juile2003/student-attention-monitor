#!/usr/bin/env bash
set -euo pipefail

# Cross-platform uv-first launcher script for macOS and Linux
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"

PORT="8501"
RUN_TESTS=false
HEADLESS=false
FORCE_SYNC=false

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
        --sync)
            FORCE_SYNC=true
            shift
            ;;
        --port)
            PORT="${2:-8501}"
            shift 2
            ;;
        -h|--help)
            echo "Usage: ./run.sh [--test] [--port 8501] [--headless] [--sync]"
            echo "  --test       Run unit tests instead of launching the dashboard"
            echo "  --port PORT  Streamlit server port (default: 8501)"
            echo "  --headless   Run Streamlit in headless mode (no browser auto-open)"
            echo "  --sync       Run 'uv sync --locked' before executing"
            exit 0
            ;;
        *)
            echo "Unknown option: $1" >&2
            exit 1
            ;;
    esac
done

if [ ! -x ".venv/bin/python" ]; then
    echo "Virtual environment not found. Running setup.sh first..."
    bash "$SCRIPT_DIR/setup.sh"
fi

if [ "$FORCE_SYNC" = true ] && command -v uv >/dev/null 2>&1; then
    uv sync --locked --python 3.12 || uv sync --python 3.12
fi

export MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/matplotlib_cache}"
mkdir -p "$MPLCONFIGDIR"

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
    exec uv run --no-sync streamlit "${STREAMLIT_ARGS[@]}"
fi
exec .venv/bin/python -m streamlit "${STREAMLIT_ARGS[@]}"
