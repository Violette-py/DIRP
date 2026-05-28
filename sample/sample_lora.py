import argparse

from diffusers import DPMSolverMultistepScheduler, StableDiffusionPipeline

from utils import generate_images, parse_dtype


def parse_args():
    parser = argparse.ArgumentParser(description='Sample from a Stable Diffusion LoRA checkpoint.')
    parser.add_argument('--base_model', required=True)
    parser.add_argument('--lora_dir', required=True)
    parser.add_argument('--weight_name', default='pytorch_lora_weights.safetensors')
    parser.add_argument('--lora_scale', type=float, default=1.0)
    parser.add_argument('--output_dir', required=True)
    parser.add_argument('--prompt', required=True)
    parser.add_argument('--num_images', type=int, default=500)
    parser.add_argument('--batch_size', type=int, default=4)
    parser.add_argument('--num_inference_steps', type=int, default=50)
    parser.add_argument('--guidance_scale', type=float, default=7.5)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--dtype', choices=['fp16', 'bf16', 'fp32'], default='fp16')
    parser.add_argument('--no_xformers', action='store_true')
    return parser.parse_args()


def main():
    args = parse_args()
    dtype = parse_dtype(args.dtype)
    pipe = StableDiffusionPipeline.from_pretrained(args.base_model, torch_dtype=dtype, safety_checker=None).to(args.device)
    pipe.load_lora_weights(args.lora_dir, weight_name=args.weight_name, adapter_name='dirp')
    if hasattr(pipe, 'set_adapters'):
        pipe.set_adapters('dirp', adapter_weights=args.lora_scale)
    pipe.scheduler = DPMSolverMultistepScheduler.from_config(pipe.scheduler.config)
    pipe.enable_attention_slicing()
    if not args.no_xformers:
        pipe.enable_xformers_memory_efficient_attention()
    generate_images(
        pipe=pipe,
        prompt=args.prompt,
        output_dir=args.output_dir,
        num_images=args.num_images,
        batch_size=args.batch_size,
        seed=None if args.seed == -1 else args.seed,
        device=args.device,
        num_inference_steps=args.num_inference_steps,
        guidance_scale=args.guidance_scale,
    )


if __name__ == '__main__':
    main()
