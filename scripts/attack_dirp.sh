#!/usr/bin/env bash

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONPATH="${PROJECT_ROOT}:${PYTHONPATH:-}"
PY_SCRIPT="dirp/dirp_main.py"

# =========================
# =========================
GPU=0

DATASET="wikiart"
# DATASET="pokemon"

DATA_ROOT="./data/${DATASET}"
MODEL_NAME="stabilityai/stable-diffusion-2-1-base"
CACHE_DIR=""   # set to local cache path if model is downloaded, e.g. /path/to/huggingface/hub

# =========================
# =========================
# Budget note: the paper defines budgets in [0,1] pixel space
# (perturb budget = 16/255, attack budget = 24/255). In the code,
# images are normalized to [-1,1], so budgets are doubled.
# The default EPS below corresponds to 24/255 in [0,1] space.
EPS=0.188235   # 48/255 in [-1,1] space = 24/255 in [0,1] paper notation
LR=1.0
EPOCHS=500

if [[ "$DATASET" == "wikiart" ]]; then
  SUBSETS=(
    "albrecht-durer"
    "camille-pissarro"
    "childe-hassam"
    "claude-monet"
  )
  PERTURB_METHODS=(
    # "clean"
    "anti-dreambooth"
    "glaze"
    "metacloak"
    "mist"
  )
else
  if [[ "$DATASET" == "pokemon" ]]; then
    SUBSETS=(
      "pikachu"
      "charizard"
      "pansage"
      "sawsbuck"
    )
    PERTURB_METHODS=(
      # "clean"
      "siren"
      "diagnosis"
    )
  else
    echo "[ERROR] Unknown DATASET: $DATASET"
    exit 1
  fi
fi

# =========================
# =========================
run_one () {
  local subset="$1"
  local perturb="$2"

  local input_dir="${DATA_ROOT}/${perturb}_none/${subset}"
  local output_dir="${DATA_ROOT}/${perturb}_dirp/${subset}"

  if [[ ! -d "$input_dir" ]]; then
    echo "[SKIP] Not found: $input_dir"
    return 0
  fi

  mkdir -p "$output_dir"

  echo "============================================================"
  echo "[RUN] subset=${subset}  perturb=${perturb}"
  echo "      INPUT_DIR=${input_dir}"
  echo "      OUTPUT_DIR=${output_dir}"
  echo "      EPS=${EPS}  LR=${LR}  EPOCHS=${EPOCHS}"
  echo "      GPU=${GPU}"
  echo "============================================================"

  cmd=(
    env CUDA_VISIBLE_DEVICES="${GPU}" python "${PY_SCRIPT}"
    --input_dir  "${input_dir}"
    --output_dir "${output_dir}"
    --model      "${MODEL_NAME}"
    --device     "cuda:0"
    --eps        "${EPS}"
    --lr         "${LR}"
    --epochs     "${EPOCHS}"
    --protection_method "${perturb}"
  )

  if [[ -n "${CACHE_DIR}" ]]; then
    cmd+=(--cache_dir "${CACHE_DIR}")
  fi

  "${cmd[@]}"
}

# =========================
# =========================
for subset in "${SUBSETS[@]}"; do
  for perturb in "${PERTURB_METHODS[@]}"; do
    run_one "$subset" "$perturb"
  done
done
