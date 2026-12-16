#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="${PYTHON:-python}"

if ! command -v "$PYTHON" >/dev/null 2>&1; then
    echo "Python executable not found: $PYTHON" >&2
    exit 1
fi

"$PYTHON" "$ROOT_DIR/3_code/code/parser.py"
"$PYTHON" "$ROOT_DIR/3_code/code/skyplot_baseline.py"
"$PYTHON" "$ROOT_DIR/3_code/code/make_labels.py" --version v2
"$PYTHON" "$ROOT_DIR/3_code/code/shadow_table.py" --version v2
"$PYTHON" "$ROOT_DIR/3_code/code/physics_plot.py" \
    --input "$ROOT_DIR/3_code/results/analysis/shadow_tables/v2/shadow_table_per_signal.csv"
"$PYTHON" "$ROOT_DIR/3_code/code/event_aligned.py" --version v2
"$PYTHON" "$ROOT_DIR/3_code/code/detector_pipeline.py" \
    --label-version v2 \
    --output-version v2
