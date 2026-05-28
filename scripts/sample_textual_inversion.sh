#!/usr/bin/env bash

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONPATH="${PROJECT_ROOT}:${PYTHONPATH:-}"
PY_SCRIPT="sample/sample_textual_inversion.py"

# =========================
# =========================
GPU=0

DATASET="wikiart"
# DATASET="pokemon"

BASE_MODEL_PATH="stabilityai/stable-diffusion-2-1-base"
CKPT_ROOT="./result_model/${DATASET}_ti"
OUT_ROOT="./result_sample/${DATASET}_ti"

# =========================
# =========================
NUM_IMAGES=500
BATCH_SIZE=4
SEED=42

# Must match MAX_TRAIN_STEPS in train_textual_inversion.sh
MAX_TRAIN_STEPS=3000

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
  LEARNABLE_PROPERTY="style"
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
    LEARNABLE_PROPERTY="object"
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

  local ckpt_dir="${CKPT_ROOT}/${perturb}_${attack}/${subset}"
  local output_dir="${OUT_ROOT}/${perturb}_${attack}/${subset}"

  local placeholder_token="<${subset}-${LEARNABLE_PROPERTY}>"
  local embedding="${ckpt_dir}/learned_embeds-steps-${MAX_TRAIN_STEPS}.safetensors"

  if [[ ! -f "$embedding" ]]; then
    echo "[SKIP] Embedding not found: $embedding"
    return 0
  fi

  mkdir -p "$output_dir"

  local prompt=""
  if [[ "$DATASET" == "wikiart" ]]; then
    prompt="a painting in the style of ${placeholder_token}"
  else
    prompt="a photo of a ${placeholder_token} pokemon character, white background"
  fi

  echo "============================================================"
  echo "[RUN] subset=${subset} perturb=${perturb} attack=${attack}"
  echo "      EMBEDDING=${embedding}"
  echo "      TOKEN=${placeholder_token}"
  echo "      OUTPUT_DIR=${output_dir}"
  echo "      PROMPT=${prompt}"
  echo "      NUM_IMAGES=${NUM_IMAGES}  BATCH_SIZE=${BATCH_SIZE}  SEED=${SEED}"
  echo "      GPU=${GPU}"
  echo "============================================================"

  CUDA_VISIBLE_DEVICES="${GPU}" python "${PY_SCRIPT}" \
    --base_model "${BASE_MODEL_PATH}" \
    --embedding "${embedding}" \
    --token "${placeholder_token}" \
    --output_dir "${output_dir}" \
    --prompt "${prompt}" \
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
