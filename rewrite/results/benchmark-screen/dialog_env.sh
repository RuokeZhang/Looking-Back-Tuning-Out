export ROOT=/gpfs/projects/stf/cutecat/partnr
export XDG_CACHE_HOME="$ROOT/cache" TMPDIR="$ROOT/tmp"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PATH="$ROOT/sim/bin:$PATH" LD_LIBRARY_PATH="$ROOT/sim/lib:${LD_LIBRARY_PATH:-}"
export MAGNUM_LOG=quiet HABITAT_SIM_LOG=quiet HF_HUB_OFFLINE=1 WANDB_MODE=disabled
cd "$ROOT/llawco/LLawCo_partnr"
export PYTHONPATH="$PWD:$PWD/third_party/habitat-lab/habitat-lab:$PWD/third_party/habitat-lab/habitat-baselines:$PWD/third_party/transformers-CFG:$PWD/third_party/semantic_exploration:$ROOT/dialog_deps"
