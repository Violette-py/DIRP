import math
import os
import re
from pathlib import Path

import torch


def parse_dtype(dtype):
    dtype = (dtype or 'fp16').lower()
    if dtype in ('fp16', 'float16'):
        return torch.float16
    if dtype in ('bf16', 'bfloat16'):
        return torch.bfloat16
    if dtype in ('fp32', 'float32'):
        return torch.float32
    raise ValueError(f'Unsupported dtype: {dtype}')


def sanitize_filename(text, max_len=180):
    text = re.sub(r'\s+', ' ', text.strip())
    text = re.sub(r'[\\/:*?"<>|\n\r\t]+', '_', text)
    return text.replace(' ', '_')[:max_len]


def count_existing_images(output_dir, prompt):
    output_dir = Path(output_dir)
    tag = sanitize_filename(prompt)
    if not output_dir.exists():
        return 0, 0
    indices = []
    for path in output_dir.glob(f'{tag}_*.png'):
        try:
            indices.append(int(path.stem.rsplit('_', 1)[1]))
        except ValueError:
            pass
    return (len(indices), max(indices) + 1) if indices else (0, 0)


@torch.inference_mode()
def generate_images(pipe, prompt, output_dir, num_images, batch_size, seed, device, num_inference_steps, guidance_scale):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    tag = sanitize_filename(prompt)
    existing, start_idx = count_existing_images(output_dir, prompt)
    if existing >= num_images:
        print(f'[SKIP] {output_dir} already has {existing} images for this prompt.')
        return

    remaining = num_images - existing
    global_idx = start_idx
    for batch_id in range(math.ceil(remaining / batch_size)):
        current_bs = min(batch_size, remaining - batch_id * batch_size)
        indices = list(range(global_idx, global_idx + current_bs))
        global_idx += current_bs
        generators = None
        if seed is not None:
            generators = [torch.Generator(device=device).manual_seed(seed + idx) for idx in indices]
        images = pipe(
            [prompt] * current_bs,
            num_inference_steps=num_inference_steps,
            guidance_scale=guidance_scale,
            generator=generators,
        ).images
        for image, idx in zip(images, indices):
            image.save(output_dir / f'{tag}_{idx}.png')
        if device.startswith('cuda'):
            torch.cuda.empty_cache()
    print(f'[OK] Generated {remaining} images in {output_dir}')
