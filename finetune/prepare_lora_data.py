"""
Prepare metadata.csv for LoRA fine-tuning.

Each image folder under data_lora/<dataset>/<protection>_<attack>/<subset>/
needs a metadata.csv with columns [file_name, text] so that HuggingFace
`datasets.load_dataset("imagefolder", ...)` can load images with captions.

Usage:
    python finetune/prepare_lora_data.py --data_root data_lora/wikiart  --dataset wikiart
    python finetune/prepare_lora_data.py --data_root data_lora/pokemon  --dataset pokemon
"""

import argparse
import csv
from pathlib import Path

IMG_EXTS = {".png", ".jpg", ".jpeg", ".webp"}

PROMPTS = {
    "wikiart": "a painting by artist {subset}",
    "pokemon": "a photo of a {subset} pokemon character, white background",
}


def write_metadata(folder: Path, prompt: str) -> int:
    images = sorted(p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in IMG_EXTS)
    if not images:
        return 0
    with (folder / "metadata.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["file_name", "text"])
        for img in images:
            writer.writerow([img.name, prompt])
    return len(images)


def main():
    parser = argparse.ArgumentParser(description="Write metadata.csv for LoRA dataset folders.")
    parser.add_argument("--data_root", required=True, help="Path to data_lora/<dataset>/")
    parser.add_argument("--dataset", required=True, choices=list(PROMPTS), help="Dataset name")
    args = parser.parse_args()

    root = Path(args.data_root)
    if not root.exists():
        raise FileNotFoundError(f"data_root not found: {root}")

    template = PROMPTS[args.dataset]
    created = skipped = 0

    for method_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        for subset_dir in sorted(p for p in method_dir.iterdir() if p.is_dir()):
            prompt = template.format(subset=subset_dir.name)
            n = write_metadata(subset_dir, prompt)
            if n == 0:
                print(f"[SKIP] no images in {subset_dir}")
                skipped += 1
            else:
                print(f"[OK]   {subset_dir.relative_to(root)}  ({n} images)")
                created += 1

    print(f"\nDone. created={created}, skipped={skipped}")


if __name__ == "__main__":
    main()
