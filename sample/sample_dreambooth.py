import argparse

import torch
from diffusers import DPMSolverMultistepScheduler, StableDiffusionPipeline, AutoencoderKL, UNet2DConditionModel
from transformers import CLIPTextModel

from finetune.cat_adapter_utils import load_cat_adapter_into_vae
from utils import generate_images, parse_dtype, sanitize_filename, count_existing_images


def _load_unet_text_encoder(ckpt_path: str, torch_dtype: torch.dtype):
    unet = UNet2DConditionModel.from_pretrained(ckpt_path, subfolder='unet', torch_dtype=torch_dtype)
    text_encoder = CLIPTextModel.from_pretrained(ckpt_path, subfolder='text_encoder', torch_dtype=torch_dtype)
    return unet, text_encoder


def load_pipeline_baseline(*, ckpt_path, base_model_path, device, torch_dtype,
                            no_attention_slicing=False, no_xformers=False):
    unet, text_encoder = _load_unet_text_encoder(ckpt_path, torch_dtype)
    pipe = StableDiffusionPipeline.from_pretrained(
        base_model_path, unet=unet, text_encoder=text_encoder,
        torch_dtype=torch_dtype, safety_checker=None,
    ).to(device)
    if not no_attention_slicing:
        pipe.enable_attention_slicing()
    if not no_xformers:
        pipe.enable_xformers_memory_efficient_attention()
    return pipe


def load_pipeline_cat(*, ckpt_path, base_model_path, cat_adapter_path, cat_adapter_rank,
                      target_module, device, torch_dtype, no_attention_slicing=False, no_xformers=False):
    unet, text_encoder = _load_unet_text_encoder(ckpt_path, torch_dtype)
    vae = AutoencoderKL.from_pretrained(base_model_path, subfolder='vae', torch_dtype=torch_dtype)
    vae = load_cat_adapter_into_vae(
        vae=vae, cat_adapter_path=cat_adapter_path,
        cat_adapter_rank=cat_adapter_rank, target_module=target_module, strict=True,
    )
    pipe = StableDiffusionPipeline.from_pretrained(
        base_model_path, unet=unet, text_encoder=text_encoder, vae=vae,
        torch_dtype=torch_dtype, safety_checker=None,
    ).to(device)
    if not no_attention_slicing:
        pipe.enable_attention_slicing()
    if not no_xformers:
        pipe.enable_xformers_memory_efficient_attention()
    return pipe


def parse_args():
    parser = argparse.ArgumentParser(description='Sample from a DreamBooth checkpoint.')
    parser.add_argument('--base_model_path', required=True)
    parser.add_argument('--ckpt_path', required=True)
    parser.add_argument('--output_dir', required=True)
    parser.add_argument('--prompt', required=True)
    parser.add_argument('--num_images', type=int, default=500)
    parser.add_argument('--batch_size', type=int, default=4)
    parser.add_argument('--num_inference_steps', type=int, default=50)
    parser.add_argument('--guidance_scale', type=float, default=7.5)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--dtype', choices=['fp16', 'bf16', 'fp32'], default='fp16')
    parser.add_argument('--no_attention_slicing', action='store_true')
    parser.add_argument('--no_xformers', action='store_true')
    # CAT adapter
    parser.add_argument('--cat_adapter', action='store_true', default=False)
    parser.add_argument('--cat_adapter_path', type=str, default=None)
    parser.add_argument('--cat_adapter_rank', type=int, default=128)
    parser.add_argument('--target_module', type=str, default='both', choices=['both', 'encoder', 'decoder'])
    return parser.parse_args()


def main():
    args = parse_args()
    dtype = parse_dtype(args.dtype)
    seed = None if args.seed == -1 else args.seed

    tag = sanitize_filename(args.prompt)
    existing, _ = count_existing_images(args.output_dir, args.prompt)
    if existing >= args.num_images:
        print(f'[SKIP] {args.output_dir} already has {existing} images.')
        return

    if args.cat_adapter:
        if not args.cat_adapter_path:
            raise ValueError('--cat_adapter_path is required when --cat_adapter is set.')
        pipe = load_pipeline_cat(
            ckpt_path=args.ckpt_path, base_model_path=args.base_model_path,
            cat_adapter_path=args.cat_adapter_path, cat_adapter_rank=args.cat_adapter_rank,
            target_module=args.target_module, device=args.device, torch_dtype=dtype,
            no_attention_slicing=args.no_attention_slicing, no_xformers=args.no_xformers,
        )
    else:
        pipe = load_pipeline_baseline(
            ckpt_path=args.ckpt_path, base_model_path=args.base_model_path,
            device=args.device, torch_dtype=dtype,
            no_attention_slicing=args.no_attention_slicing, no_xformers=args.no_xformers,
        )

    pipe.scheduler = DPMSolverMultistepScheduler.from_config(pipe.scheduler.config)
    generate_images(
        pipe=pipe, prompt=args.prompt, output_dir=args.output_dir,
        num_images=args.num_images, batch_size=args.batch_size,
        seed=seed, device=args.device,
        num_inference_steps=args.num_inference_steps,
        guidance_scale=args.guidance_scale,
    )


if __name__ == '__main__':
    main()
