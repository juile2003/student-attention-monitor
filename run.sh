#!/usr/bin/env bash
set -euo pipefail

# Cross-platform launcher script for macOS and Linux
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

PORT="8501"
RUN_TESTS=false
HEADLESS=false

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
        --port)
            PORT="${2:-8501}"
            shift 2
            ;;
        -h|--help)
            echo "Usage: ./run.sh [--test] [--port 8501] [--headless]"
            echo "  --test       Run unit tests instead of launching the dashboard"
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

if [ ! -x ".venv/bin/python" ]; then
    echo "Virtual environment not found. Running setup.sh first..."
    bash "$SCRIPT_DIR/setup.sh"
fi

export MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/matplotlib_cache}"
mkdir -p "$MPLCONFIGDIR"

if [ "$RUN_TESTS" = true ]; then
    echo "Running pytest..."
    exec .venv/bin/pytest -v
fi

echo "Starting AI Student Attention Monitoring System on http://localhost:$PORT ..."
STREAMLIT_ARGS=("run" "app.py" "--server.port" "$PORT")
if [ "$HEADLESS" = true ]; then
    STREAMLIT_ARGS+=("--server.headless" "true")
fi

exec .venv/bin/python -m streamlit "${STREAMLIT_ARGS[@]}"
