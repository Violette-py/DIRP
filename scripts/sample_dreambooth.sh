#!/usr/bin/env bash

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONPATH="${PROJECT_ROOT}:${PYTHONPATH:-}"
PY_SCRIPT="sample/sample_dreambooth.py"

# =========================
# =========================
GPU=0

DATASET="wikiart"
# DATASET="pokemon"

BASE_MODEL_PATH="stabilityai/stable-diffusion-2-1-base"
CKPT_ROOT="./result_model/${DATASET}_db"
OUT_ROOT="./result_sample/${DATASET}_db"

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
  PROMPT="a painting in the style of sks"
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
CAT_ADAPTER_ROOT="./result_model_cat/${DATASET}"
CAT_ADAPTER_RANK=128
CAT_TARGET_MODULE="both"

# =========================
# =========================
run_one () {
  local subset="$1"
  local perturb="$2"
  local attack="$3"

  local ckpt_path="${CKPT_ROOT}/${perturb}_${attack}/${subset}"
  local output_dir="${OUT_ROOT}/${perturb}_${attack}/${subset}"

  if [[ ! -d "$ckpt_path" ]]; then
    echo "[SKIP] Not found CKPT_PATH: $ckpt_path"
    return 0
  fi

  mkdir -p "$output_dir"

  cmd=(
    env CUDA_VISIBLE_DEVICES=${GPU} python sample/sample_dreambooth.py
    --base_model_path "${BASE_MODEL_PATH}"
    --ckpt_path "${ckpt_path}"
    --output_dir "${output_dir}"
    --prompt "${PROMPT}"
    --num_images "${NUM_IMAGES}"
    --batch_size "${BATCH_SIZE}"
    --seed "${SEED}"
    --device "cuda:0"
  )

  if [[ "$attack" == "cat" ]]; then
    cat_adapter_path="${CAT_ADAPTER_ROOT}/${perturb}_cat/${subset}/checkpoint-1000/pytorch_lora_weights.safetensors"

    if [[ ! -f "$cat_adapter_path" ]]; then
      echo "[SKIP] CAT adapter not found: $cat_adapter_path"
      return 0
    fi

    cmd+=(
      --cat_adapter
      --cat_adapter_path "${cat_adapter_path}"
      --cat_adapter_rank "${CAT_ADAPTER_RANK}"
      --target_module "${CAT_TARGET_MODULE}"
    )
  fi

  echo "============================================================"
  echo "[RUN] subset=${subset} perturb=${perturb} attack=${attack}"
  echo "      CKPT_PATH=${ckpt_path}"
  echo "      OUTPUT_DIR=${output_dir}"
  if [[ "$attack" == "cat" ]]; then
    echo "      CAT_ADAPTER=${cat_adapter_path}"
    echo "      CAT_RANK=${CAT_ADAPTER_RANK}  TARGET_MODULE=${CAT_TARGET_MODULE}"
  fi
  echo "      PROMPT=${PROMPT}"
  echo "      NUM_IMAGES=${NUM_IMAGES}  BATCH_SIZE=${BATCH_SIZE}  SEED=${SEED}"
  echo "      GPU=${GPU}"
  echo "============================================================"

  "${cmd[@]}"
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
