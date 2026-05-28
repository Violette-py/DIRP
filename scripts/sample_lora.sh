#!/usr/bin/env bash

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONPATH="${PROJECT_ROOT}:${PYTHONPATH:-}"
PY_SCRIPT="sample/sample_lora.py"

# =========================
# =========================
GPU=0

DATASET="wikiart"
# DATASET="pokemon"

BASE_MODEL_PATH="stabilityai/stable-diffusion-2-1-base"
CKPT_ROOT="./result_model/${DATASET}_lora"
OUT_ROOT="./result_sample/${DATASET}_lora"

# =========================
# =========================
NUM_IMAGES=500
BATCH_SIZE=4
SEED=42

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
  PROMPT="a painting by artist sks"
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
    PROMPT="a photo of a sks pokemon character, white background"
  else
    echo "[ERROR] Unknown DATASET: $DATASET"
    exit 1
  fi
fi

ATTACK_METHODS=(
  "none"
  "da"
  "va"
  "impress"
  "nu"
  "cat"
  "gridpure"
  "pdm_pure"
  "dirp"
)

# =========================
# =========================
run_one () {
  local subset="$1"
  local perturb="$2"
  local attack="$3"

  local lora_dir="${CKPT_ROOT}/${perturb}_${attack}/${subset}"
  local output_dir="${OUT_ROOT}/${perturb}_${attack}/${subset}"

  if [[ ! -d "$lora_dir" ]]; then
    echo "[SKIP] Not found CKPT: $lora_dir"
    return 0
  fi

  mkdir -p "$output_dir"

  echo "============================================================"
  echo "[RUN] subset=${subset} perturb=${perturb} attack=${attack}"
  echo "      LORA_DIR=${lora_dir}"
  echo "      OUTPUT_DIR=${output_dir}"
  echo "      PROMPT=${PROMPT}"
  echo "      NUM_IMAGES=${NUM_IMAGES}  BATCH_SIZE=${BATCH_SIZE}  SEED=${SEED}"
  echo "      GPU=${GPU}"
  echo "============================================================"

  CUDA_VISIBLE_DEVICES="${GPU}" python "${PY_SCRIPT}" \
    --base_model "${BASE_MODEL_PATH}" \
    --lora_dir "${lora_dir}" \
    --output_dir "${output_dir}" \
    --prompt "${PROMPT}" \
    --num_images "${NUM_IMAGES}" \
    --batch_size "${BATCH_SIZE}" \
    --seed "${SEED}" \
    --device "cuda:0"
}

# =========================
# =========================
for subset in "${SUBSETS[@]}"; do
  for perturb in "${PERTURB_METHODS[@]}"; do
    for attack in "${ATTACK_METHODS[@]}"; do
      run_one "$subset" "$perturb" "$attack"
    done
  done
done
