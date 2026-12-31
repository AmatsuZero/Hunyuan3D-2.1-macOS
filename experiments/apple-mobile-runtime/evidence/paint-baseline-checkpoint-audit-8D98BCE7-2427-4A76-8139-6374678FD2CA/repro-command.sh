#!/bin/sh
set -eu
PY=/Users/daubert/Github/Hunyuan3D-2.1-macOS/.venv/bin/python
PYTHONPATH=/Users/daubert/Github/Hunyuan3D-2.1-macOS/Hunyuan3DKit/fixtures \
  RUN=experiments/apple-mobile-runtime/evidence/paint-baseline-checkpoint-audit-8D98BCE7-2427-4A76-8139-6374678FD2CA HIST=experiments/apple-mobile-runtime/evidence/paint-engine-matched-q8-20261231.cTSBc9/mac-aloe-dense CURR=experiments/apple-mobile-runtime/evidence/paint-baseline-checkpoint-audit-A39F2C21-4525-4D92-B805-624F664A19EE/current-dense-output \
  $PY experiments/apple-mobile-runtime/evidence/paint-baseline-checkpoint-audit-8D98BCE7-2427-4A76-8139-6374678FD2CA/compare_checkpoints.py
