#!/bin/bash
# Generate paper figures for the technical evaluation.
#   Fig. 5: figures/figure5.pdf
#   Fig. 6: figures/figure6.pdf
#   Fig. 7: figures/figure7.pdf

set -e
cd "$(dirname "$0")"

uv run --project .. study_1/plot.py
uv run --project .. plot_studies_2_3.py

echo "Plotting complete. See figures/"
