import argparse
import csv
from datetime import datetime, timezone
from pathlib import Path

from cleanfid import fid

IMAGE_EXTENSIONS = {'.jpg', '.jpeg', '.png', '.bmp', '.webp', '.tif', '.tiff'}


def list_images(folder):
    root = Path(folder)
    if not root.exists():
        return []
    return sorted(p for p in root.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS)


def parse_args():
    parser = argparse.ArgumentParser(description='Compute CleanFID between two image folders.')
    parser.add_argument('--ref_dir', required=True)
    parser.add_argument('--test_dir', required=True)
    parser.add_argument('--out_csv', required=True)
    parser.add_argument('--subset', default='')
    parser.add_argument('--protection', default='')
    parser.add_argument('--attack', default='')
    parser.add_argument('--device', default='cuda')
    return parser.parse_args()


def main():
    args = parse_args()
    ref_count = len(list_images(args.ref_dir))
    test_count = len(list_images(args.test_dir))
    if ref_count == 0 or test_count == 0:
        raise ValueError(f'Empty folder: ref_count={ref_count}, test_count={test_count}')
    value = fid.compute_fid(args.ref_dir, args.test_dir, mode='clean', device=args.device)

    out_csv = Path(args.out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ['run_time', 'subset', 'protection', 'attack', 'ref_dir', 'test_dir', 'ref_count', 'test_count', 'fid']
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
            'ref_count': ref_count,
            'test_count': test_count,
            'fid': float(value),
        })
    print(f'[OK] FID={float(value):.6f}')


if __name__ == '__main__':
    main()
