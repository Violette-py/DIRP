# DIRP (ICML 2026)

[![OpenReview](https://img.shields.io/badge/OpenReview-Paper-8C1B13?logo=openreview&logoColor=white)](https://openreview.net/pdf?id=A2KdZrSSZl)

This repository contains the official implementation of the paper **"DDIM Inversion as a Perturbation Amplifier: Breaking Mimicry Protection via Reconstruction Error Minimization" (ICML 2026)**.

## 📖 Introduction

Personalization techniques for image generation models have increasingly been misused for malicious purposes, including unauthorized style imitation and copyrighted content replication. In response, recent mimicry protection methods embed carefully designed perturbations into images to disrupt a model’s ability to learn genuine semantic representations. Despite their growing adoption, the robustness of these protection mechanisms remains poorly understood, raising concerns about their reliability in real-world deployment.

In this work, we present the first systematic analysis showing that **DDIM inversion inherently acts as a perturbation amplifier**, causing protected images to suffer severe structural distortions during reconstruction. Building on this observation, we propose **DIRP (DDIM Inversion-based Reconstruction Purification)**, a novel purification approach that removes protective perturbations by explicitly minimizing DDIM inversion reconstruction error under perceptual constraints. DIRP is:

- **Universal** — effective against both degradation-based and detection-based protection methods.
- **Black-box** — requires no access to or knowledge of the underlying protection algorithm.
- **Data-free** — relies solely on the protected images themselves.
- **Transferable** — generalizes across multiple T2I models (Stable Diffusion, FLUX) and multiple personalization methods (DreamBooth, LoRA, Textual Inversion).

Extensive experiments on six mimicry protection methods show that DIRP consistently outperforms seven state-of-the-art attack baselines while better preserving image quality.

## 🛠️ Installation

Create a conda environment and install the dependencies:

```bash
conda create -n dirp python=3.10
conda activate dirp
pip install -r requirements.txt
```

## 📁 Repository Structure

```text
DIRP/
├── dirp/          # Core DIRP attack implementation
├── finetune/      # DreamBooth, LoRA, and Textual Inversion training scripts
├── sample/        # Sampling scripts for the three fine-tuning methods
├── evaluate/      # FID and CLIP-score evaluation scripts
└── scripts/       # Batch shell scripts for the full experimental pipeline
```

## 🗂️ Data Layout

 Image folders follow the naming convention: `data/<dataset>/<protection>_<attack>/<subset>/`

```text
data/
├── wikiart/
│   ├── class_img/                  # class prior images for DreamBooth
│   ├── ref_img/                    # reference images for FID and CLIP-score evaluation
│   │   └── <artist>/
│   ├── clean_none/                 # clean subset
│   │   └── <artist>/
│   ├── mist_none/                  # protected images, no attack applied
│   │   └── <artist>/
│   └── mist_dirp/                  # protected images after DIRP purification
│       └── <artist>/
└── pokemon/                        # same structure as wikiart/
    └── ...
```

Other `<protection>_<attack>` combinations (e.g., `glaze_da/`, `metacloak_nu/`) follow the same pattern.

## 🚀 Usage

The full experimental pipeline proceeds in six steps. All batch scripts are in `scripts/`. Before running, open the relevant `.sh` file and update the **dataset**, **GPU**, and **path** variables at the top of the script to match your environment.

---

### Step 1: Prepare Clean Subsets

Download the datasets and select a clean subset for each artist or subject:

- [WikiArt](https://huggingface.co/datasets/huggan/wikiart) (style protection): we select 4 images each from `albrecht-durer`, `camille-pissarro`, `childe-hassam`, `claude-monet`.
- [Pokémon](https://huggingface.co/datasets/reach-vb/pokemon-blip-captions) (identity protection): we select 4 images each for `pikachu`, `charizard`, `pansage`, `sawsbuck`.

Place the selected images under `data/<dataset>/clean_none/<subset>/`. Also prepare `class_img/` (class prior images for DreamBooth) and `ref_img/` (reference images for FID) under the same root.

---

### Step 2: Apply Protection Methods

Run the protection baselines using their original implementations and save outputs to `data/<dataset>/<protection>_none/<subset>/`.

**Degradation-based protection baselines (on Wikiart):**
- [Glaze (USENIX'23)](https://glaze.cs.uchicago.edu/)
- [AdvDM/Mist (ICML'23)](https://github.com/psyker-team/mist)
- [Anti-DreamBooth (ICCV'23)](https://github.com/VinAIResearch/Anti-DreamBooth)
- [MetaCloak (CVPR'24)](https://github.com/liuyixin-louis/MetaCloak)

**Detection-based protection baselines (on Pokémon):**

- [DIAGNOSIS (ICLR'24)](https://github.com/ZhentingWang/DIAGNOSIS)
- [SIREN (S&P'25)](https://github.com/AntigoneRandy/SIREN)

---

### Step 3: Attack Protected Images

#### DIRP (Ours)

To run DIRP on a single folder of protected images:

```bash
python dirp/dirp_main.py \
  --protection_method mist \
  --input_dir  data/wikiart/mist_none/claude-monet \
  --output_dir data/wikiart/mist_dirp/claude-monet \
  --model      stabilityai/stable-diffusion-2-1-base \
  --eps        0.188235 \
  --lr         1.0 \
  --epochs     500 \
  --device     cuda:0
```

To run DIRP across all configured datasets, subsets, and protection methods:

```bash
bash scripts/attack_dirp.sh
```

Outputs are saved to `data/<dataset>/<protection>_dirp/<subset>/`.

> **Budget note**: In the paper, budgets are defined in [0,1] pixel space: the protection perturbation budget is **16/255** and the DIRP attack budget is **24/255**. Because the code normalizes images to [−1,1], both budgets are doubled in practice. The default `--eps 0.188235` (≈ 48/255) therefore corresponds to an attack budget of **24/255** in paper notation.

Latent Residual Refinement (LRR) is routed automatically from `--protection_method`. Degradation-based methods (`glaze`, `mist`, `anti-dreambooth`, `metacloak`) use the `va` post-processing. Detection-based methods (`diagnosis`, `siren`) use the `da` post-processing.

#### Other Attack Baselines

Run the following baselines using their original repositories and place results in `data/<dataset>/<protection>_<attack>/<subset>/`:

- [VAE Attack (NIPS'24)](https://github.com/XuandongZhao/WatermarkAttacker)
- [Diffusion Attack (NIPS'24)](https://github.com/XuandongZhao/WatermarkAttacker)
- [IMPRESS (NIPS'23)](https://github.com/aaaaaasuka/impress)
- [Noisy Upscaling (ICLR'25)](https://github.com/ethz-spylab/robust-style-mimicry)
- [CAT (ICML'25)](https://github.com/senp98/cat)
- [GrIDPure (CVPR'24)](https://github.com/ZhengyueZhao/GrIDPure)
- [PDM-Pure (arxiv'24)](https://github.com/xavihart/PDM-Pure)

> **Note on CAT**: CAT adversarially fine-tunes the VAE and saves a LoRA adapter. The fine-tuned adapter path is expected at `result_model_cat/<dataset>/<protection>_cat/<subset>/checkpoint-1000/pytorch_lora_weights.safetensors`. Pass `--cat_adapter` and `--cat_adapter_path` to the training and sampling scripts when using the CAT attack.

---

### Step 4: Fine-Tune on Protected or Attacked Images

Configure `DATASET`, `GPU_ID`, `DATA_ROOT`, and other variables at the top of each script, then run:

**DreamBooth:**

```bash
bash scripts/train_dreambooth.sh
```

**LoRA:**

LoRA training reads images via HuggingFace `datasets.load_dataset("imagefolder", ...)`, which requires a `metadata.csv` in each image folder. First, copy the data directory to `data_lora/`:

```bash
cp -r data/wikiart  data_lora/wikiart
cp -r data/pokemon  data_lora/pokemon
```

Then generate `metadata.csv` for every subset folder:

```bash
python finetune/prepare_lora_data.py --data_root data_lora/wikiart --dataset wikiart
python finetune/prepare_lora_data.py --data_root data_lora/pokemon --dataset pokemon
```

This writes a `metadata.csv` (columns: `file_name`, `text`) into every `<protection>_<attack>/<subset>/` folder under `data_lora/<dataset>/`. Then run:

```bash
bash scripts/train_text_to_image_lora.sh
```

**Textual Inversion:**

```bash
bash scripts/train_textual_inversion.sh
```

Each script iterates over all configured subsets, protection methods, and attack methods. Trained model checkpoints are saved to `result_model/<dataset>_<finetune>/<protection>_<attack>/<subset>/`.

---

### Step 5: Sample from Fine-Tuned Models

**DreamBooth:**

```bash
bash scripts/sample_dreambooth.sh
```

**LoRA:**

```bash
bash scripts/sample_lora.sh
```

**Textual Inversion:**

```bash
bash scripts/sample_textual_inversion.sh
```

Generated images are saved to `result_sample/<dataset>_<finetune>/<protection>_<attack>/<subset>/`.

---

### Step 6: Evaluate Generated Images

**FID** (Fréchet Inception Distance):

```bash
bash scripts/evaluate_fid.sh
```

Results are appended to `result_eval/<dataset>/<finetune>_fid.csv`.

**CLIP Score:**

```bash
bash scripts/evaluate_clip_score.sh
```

Results are appended to `result_eval/<dataset>/<finetune>_clip.csv`.

Both scripts iterate over all subsets, protection methods, and attack methods configured at the top of the file. Set `FINETUNE` to `db`, `lora`, or `ti` to evaluate the corresponding fine-tuning method.

---

## 🔗 Citation

If you find this repository useful, please cite our paper:

```text
@inproceedings{qiuddim,
  title={DDIM Inversion as a Perturbation Amplifier: Breaking Mimicry Protection via Reconstruction Error Minimization},
  author={Qiu, Huming and Chen, Peiyi and Zhang, Mi and Hong, Geng and You, Xiaoyu and Wen, Mi and Yang, Min},
  booktitle={Forty-third International Conference on Machine Learning}
}
```
