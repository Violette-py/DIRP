#!/usr/bin/env bash

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# =========================
# =========================
DEVICE="cuda"
GPU=0

DATASET="wikiart"
# DATASET="pokemon"

FINETUNE="db"
# FINETUNE="lora"
# FINETUNE="ti"

TEST_ROOT="./result_sample/${DATASET}_${FINETUNE}"
REF_ROOT="./data/${DATASET}/ref_img"

PY_SCRIPT="evaluate/fid.py"

OUT_CSV="./result_eval/${DATASET}/${FINETUNE}_fid.csv"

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

  local ref_dir="${REF_ROOT}/${subset}"
  local test_dir="${TEST_ROOT}/${perturb}_${attack}/${subset}"

  echo "============================================================"
  echo "[RUN] subset=${subset} perturb=${perturb} attack=${attack}"
  echo "      REF_DIR=${ref_dir}"
  echo "      TEST_DIR=${test_dir}"
  echo "      DEVICE=${DEVICE}"
  echo "      OUT_CSV=${OUT_CSV}"
  echo "============================================================"

  if [[ ! -d "${test_dir}" ]]; then
    echo "[SKIP] test_dir not found: ${test_dir}"
    return 0
  fi

  CUDA_VISIBLE_DEVICES="${GPU}" python "${PY_SCRIPT}" \
    --subset "${subset}" \
    --protection "${perturb}" \
    --attack "${attack}" \
    --ref_dir "${ref_dir}" \
    --test_dir "${test_dir}" \
    --device "${DEVICE}" \
    --out_csv "${OUT_CSV}"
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
