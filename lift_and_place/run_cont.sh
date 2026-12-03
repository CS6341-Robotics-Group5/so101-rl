#!/bin/bash
# policy-cont chain (2026-12-02; 6 workers after an 8-worker run crashed the laptop): collect -> copy -> sim eval. Log: runs/cont_overnight.log
set -e
cd "$(dirname "$0")"
export PYTHONPATH=.
uv run python -u cont_bc.py collect --demos 8000 --workers 6
SO101_BC_DEVICE=cpu uv run python -u robust_bc.py train --demos-file demos/place_cont.npz --seed 1 --episodes 0 --workers 6
latest=$(ls -td runs/robustbc_place_cont_s1_* | head -1)
mkdir -p policy-cont && cp "$latest"/model.zip "$latest"/vecnormalize.pkl policy-cont/
echo "policy-cont <- $latest"
uv run python -u cont_bc.py eval policy-slow policy-cont --episodes 100 --workers 6
