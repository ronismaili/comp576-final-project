#!/usr/bin/env bash
# One-click run of the FHNN pipeline (Linux, macOS, Git Bash): ./run_all.sh [--list | --dry-run | --only ... ]
# Creates the conda env vci-fhnn from environment.yml when it is missing, then runs run_all.py in it.
set -euo pipefail
cd "$(dirname "$0")"
command -v conda >/dev/null || { echo "conda not found. Install Anaconda or Miniconda first."; exit 1; }
conda run -n vci-fhnn python -c "import torch" >/dev/null 2>&1 || conda env create -f environment.yml
exec conda run --no-capture-output -n vci-fhnn python -X utf8 run_all.py "$@"
