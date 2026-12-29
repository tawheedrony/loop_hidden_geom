#!/bin/bash
# The whole study. Needs a GPU with about 70 GB of memory for Muse (the other models are far smaller), some 40 GB of
# disk for hidden states, and several hours. To redraw the figures from the published numbers, run only the last part.
set -euo pipefail
cd "$(dirname "$0")"
MODELS="muse qwen35 nanbeige42 nanbeige43 inkling inkling_base dory huginn"

python -m loopgeom.data

# GPU
for m in $MODELS; do python -m loopgeom.extract "$m"; done
for m in nanbeige42 nanbeige43 dory; do python -m loopgeom.ablate "$m" calibrate ablate inputs; done
python -m loopgeom.ablate dory all_boundaries
python -m loopgeom.ablate qwen35 calibrate ablate
python -m loopgeom.huginn_convergence precision start

# CPU
for step in analyze similarity direction updates; do python -m "loopgeom.$step" $MODELS; done
python -m loopgeom.huginn_convergence trajectory

# Figures
python -m plots.all_models
python -m plots.blog
