#!/bin/bash
#SBATCH -A stf
#SBATCH -p gpu-h200
#SBATCH --gpus=1
#SBATCH -c 8
#SBATCH --mem=24G
#SBATCH -t 00:05:00
#SBATCH -J partnr-check
#SBATCH -o trace-%j.log
set -eo pipefail
ulimit -c 0
work=$(mktemp -d /tmp/dialog.XXXXXXXX)
trap 'rm -rf "$work"' EXIT
tar xzf tmp/dialog-deps.tgz -C "$work"
source dialog_env.sh
mkdir -p "$work/habitat_baselines"
echo "from pkgutil import extend_path; __path__ = extend_path(__path__, __name__)" > "$work/habitat_baselines/__init__.py"
export PYTHONPATH="$work:${PYTHONPATH%:$ROOT/dialog_deps}"
python3 -u "$ROOT/grounding/trace_check.py"
