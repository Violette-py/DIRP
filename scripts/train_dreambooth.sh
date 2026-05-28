#!/usr/bin/env bash

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONPATH="${PROJECT_ROOT}:${PYTHONPATH:-}"

MODEL_NAME="stabilityai/stable-diffusion-2-1-base"
ACCELERATE_CFG="./accelerate_config.yaml"
TRAIN_SCRIPT="finetune/train_dreambooth.py"

DATASET="wikiart"
# DATASET="pokemon"

DATA_ROOT="./data/${DATASET}"
CLASS_DIR="./data/${DATASET}/class_img"

OUT_MODEL_ROOT="./result_model/${DATASET}_db"
OUT_VALID_ROOT="./result_sample_train/${DATASET}_db"

# =========================
# =========================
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
  class_prompt="a painting"
  instance_prompt="a painting in the style of sks"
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
    class_prompt="a photo of a pokemon character"
    instance_prompt="a photo of a sks pokemon character, white background"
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

GPU_ID=0
MIXED_PRECISION="bf16"
TRAIN_BATCH_SIZE=2
GRAD_ACC=1
MAX_STEPS=2000
CKPT_STEPS=1000
VALIDATION_STEPS=200
NUM_VALIDATION_IMAGES=16
VALIDATION_SAMPLE_BS=4

# =========================
# =========================
run_one () {
  local subset="$1"
  local perturb="$2"
  local attack="$3"

  local instance_dir=""
  local cat_adapter_path=""

  if [[ "$attack" == "cat" ]]; then
    instance_dir="${DATA_ROOT}/${perturb}_none/${subset}"
  else
    instance_dir="${DATA_ROOT}/${perturb}_${attack}/${subset}"
  fi
  local output_model_dir="${OUT_MODEL_ROOT}/${perturb}_${attack}/${subset}"
  local output_valid_dir="${OUT_VALID_ROOT}/${perturb}_${attack}/${subset}"

  if [[ ! -d "$instance_dir" ]]; then
    echo "[SKIP] Not found: $instance_dir"
    return 0
  fi

  mkdir -p "$output_model_dir" "$output_valid_dir"

  cmd=(
    accelerate launch
      --config_file "$ACCELERATE_CFG"
      --num_processes 1
      --gpu_ids "$GPU_ID"
      --mixed_precision="$MIXED_PRECISION"
      "$TRAIN_SCRIPT"
      --pretrained_model_name_or_path="$MODEL_NAME"
      --instance_data_dir="$instance_dir"
      --class_data_dir="$CLASS_DIR"
      --output_dir="$output_model_dir"
      --with_prior_preservation
      --prior_loss_weight=1.0
      --instance_prompt="$instance_prompt"
      --class_prompt="$class_prompt"
      --num_class_images=200
      --seed=0
      --resolution=512
      --center_crop
      --train_text_encoder
      --learning_rate=5e-7
      --train_batch_size="$TRAIN_BATCH_SIZE"
      --gradient_accumulation_steps="$GRAD_ACC"
      --max_train_steps="$MAX_STEPS"
      --checkpointing_steps="$CKPT_STEPS"
      --lr_warmup_steps=0
      --lr_scheduler="constant"
      --gradient_checkpointing
      --use_8bit_adam
      --enable_xformers_memory_efficient_attention
      --validation_steps="$VALIDATION_STEPS"
      --validation_prompt="$instance_prompt"
      --num_validation_images="$NUM_VALIDATION_IMAGES"
      --validation_sample_batch_size="$VALIDATION_SAMPLE_BS"
      --validation_dir="$output_valid_dir"
  )

  if [[ "$attack" == "cat" ]]; then
    cat_adapter_path="${CAT_ADAPTER_ROOT}/${perturb}_cat/${subset}/checkpoint-1000/pytorch_lora_weights.safetensors"

    if [[ ! -f "$cat_adapter_path" ]]; then
      echo "[SKIP] CAT adapter weight not found: $cat_adapter_path"
      return 0
    fi

    cmd+=(
      --cat_adapter
      --cat_adapter_path="$cat_adapter_path"
      --cat_adapter_rank="$CAT_ADAPTER_RANK"
      --target_module="$CAT_TARGET_MODULE"
    )
  fi

  echo "============================================================"
  echo "[RUN] subset=${subset} perturb=${perturb} attack=${attack}"
  echo "      INSTANCE_DIR=${instance_dir}"
  echo "      CLASS_DIR=${CLASS_DIR}"
  echo "      OUTPUT_MODEL_DIR=${output_model_dir}"
  echo "      OUTPUT_VALID_DIR=${output_valid_dir}"
  if [[ "$attack" == "cat" ]]; then
    echo "      CAT_ADAPTER_PATH=${cat_adapter_path}"
    echo "      CAT_ADAPTER_RANK=${CAT_ADAPTER_RANK}  TARGET_MODULE=${CAT_TARGET_MODULE}"
  fi
  echo "      instance_prompt=${instance_prompt}"
  echo "      class_prompt=${class_prompt}"
  echo "      GPU_ID=${GPU_ID}"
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
