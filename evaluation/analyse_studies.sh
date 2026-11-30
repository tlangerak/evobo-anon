#!/bin/bash
# Run statistical analysis for all studies.
# Outputs are written to analysis_*.txt files in each study directory.

set -e
cd "$(dirname "$0")"

uv run study_1/analysis.py
uv run study_2/analysis.py
uv run study_3/analysis.py

echo "Analysis complete. See analysis_*.txt in each study directory."
