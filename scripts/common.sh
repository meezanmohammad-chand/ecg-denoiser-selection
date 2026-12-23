# Shared settings, sourced by the numbered scripts. Override any of them, for example: JOBS=8 PY=python bash scripts/03_...
set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CODE="$REPO/code"
WORK="${WORK:-$REPO/work}"        # everything the scripts create goes here; results/ and models/ are never written to
RAW="${RAW:-$WORK/raw}"           # PhysioNet downloads
JOBS="${JOBS:-4}"                 # parallel single-thread jobs
PY="${PY:-python3}"
SEEDS="2027 2028 2029 2030 2031"
# Released weights by default. After 02_train.sh, use your own with: MODELS="$PWD/work/models"
MODELS="${MODELS:-$REPO/models}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
mkdir -p "$WORK/logs"
cd "$WORK"
