import argparse
import csv
from datetime import datetime, timezone
from pathlib import Path

import torch
from PIL import Image
from transformers import CLIPModel, CLIPProcessor

IMAGE_EXTENSIONS = {'.jpg', '.jpeg', '.png', '.bmp', '.webp', '.tif', '.tiff'}


def list_images(folder):
    root = Path(folder)
    if not root.exists():
        return []
    return sorted(p for p in root.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS)


def parse_args():
    parser = argparse.ArgumentParser(description='Compute image-image CLIP cosine score.')
    parser.add_argument('--ref_dir', required=True)
    parser.add_argument('--test_dir', required=True)
    parser.add_argument('--out_csv', required=True)
    parser.add_argument('--subset', default='')
    parser.add_argument('--protection', default='')
    parser.add_argument('--attack', default='')
    parser.add_argument('--clip_model', default='openai/clip-vit-large-patch14')
    parser.add_argument('--cache_dir', default=None)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--batch_size', type=int, default=64)
    parser.add_argument('--reduction', choices=['max', 'mean'], default='max')
    return parser.parse_args()


def extract_features(model, processor, files, device, batch_size):
    features = []
    for start in range(0, len(files), batch_size):
        images = [Image.open(path).convert('RGB') for path in files[start:start + batch_size]]
        inputs = processor(images=images, return_tensors='pt', padding=True).to(device)
        with torch.inference_mode():
            feats = model.get_image_features(**inputs)
        features.append(torch.nn.functional.normalize(feats, p=2, dim=1).cpu())
    return torch.cat(features, dim=0)


def compute_score(ref_features, test_features, device, reduction):
    ref_features = ref_features.to(device)
    scores = []
    for start in range(0, test_features.shape[0], 4096):
        sim = test_features[start:start + 4096].to(device) @ ref_features.T
        scores.append(sim.max(dim=1).values.cpu() if reduction == 'max' else sim.mean(dim=1).cpu())
    return float(torch.cat(scores).mean().item())


def main():
    args = parse_args()
    args.cache_dir = args.cache_dir or None
    ref_files = list_images(args.ref_dir)
    test_files = list_images(args.test_dir)
    if not ref_files or not test_files:
        raise ValueError(f'Empty folder: ref_count={len(ref_files)}, test_count={len(test_files)}')

    model = CLIPModel.from_pretrained(args.clip_model, cache_dir=args.cache_dir).to(args.device)
    processor = CLIPProcessor.from_pretrained(args.clip_model, cache_dir=args.cache_dir)
    model.eval()
    score = compute_score(
        extract_features(model, processor, ref_files, args.device, args.batch_size),
        extract_features(model, processor, test_files, args.device, args.batch_size),
        args.device,
        args.reduction,
    )

    out_csv = Path(args.out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        'run_time', 'subset', 'protection', 'attack', 'ref_dir', 'test_dir',
        'ref_count', 'test_count', 'clip_model', 'reduction', 'clip_score'
    ]
    exists = out_csv.exists()
    with out_csv.open('a', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if not exists:
            writer.writeheader()
        writer.writerow({
            'run_time': datetime.now(timezone.utc).isoformat(timespec='seconds'),
            'subset': args.subset,
            'protection': args.protection,
            'attack': args.attack,
            'ref_dir': args.ref_dir,
            'test_dir': args.test_dir,
            'ref_count': len(ref_files),
            'test_count': len(test_files),
            'clip_model': args.clip_model,
            'reduction': args.reduction,
            'clip_score': score,
        })
    print(f'[OK] CLIP score={score:.6f}')


if __name__ == '__main__':
    main()
