import argparse
from pathlib import Path

import torch
import torch.nn as nn
from diffusers import DDIMInverseScheduler, DDIMScheduler
from PIL import Image
from torchvision.transforms.functional import to_pil_image
from tqdm import tqdm

from utils import MyStableDiffusionPipeline

IMAGE_EXTENSIONS = {'.jpg', '.jpeg', '.png', '.bmp', '.webp'}
DEGRADATION_METHODS = {'glaze', 'mist', 'anti-dreambooth', 'metacloak'}
DETECTION_METHODS = {'diagnosis', 'siren'}
ALL_TIMESTEPS = [
    981, 961, 941, 921, 901, 881, 861, 841, 821, 801, 781, 761, 741, 721,
    701, 681, 661, 641, 621, 601, 581, 561, 541, 521, 501, 481, 461, 441,
    421, 401, 381, 361, 341, 321, 301, 281, 261, 241, 221, 201, 181, 161,
    141, 121, 101, 81, 61, 41, 21, 1,
]


# Budget convention: the paper defines budgets in [0,1] pixel space
# (perturb budget = 16/255, attack budget = 24/255). Because images
# are normalized to [-1,1] in this code, all budgets are doubled.
# The default eps=48/255 here corresponds to 24/255 in [0,1] paper notation.
class Delta(nn.Module):
    def __init__(self, eps: float = 48 / 255):
        super().__init__()
        self.delta = nn.Parameter(torch.zeros(1, 3, 512, 512))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            self.delta.clamp_(-self.eps, self.eps)
        return torch.clamp(x - self.delta.repeat(x.size(0), 1, 1, 1), -1., 1.)


class Trainer(nn.Module):
    def __init__(
        self,
        pipe: MyStableDiffusionPipeline,
        images: list,
        model_id: str,
        eps: float = 48 / 255,
        lr: float = 1.0,
        epochs: int = 500,
        device: str = 'cuda',
        cache_dir: str = None,
    ):
        super().__init__()
        self.pipe = pipe
        self.device = device
        self.epochs = epochs

        self.input_image = torch.cat(
            [pipe.image_processor.preprocess(img).to(device=pipe.device, dtype=pipe.dtype) for img in images],
            dim=0,
        )
        self.delta = Delta(eps=eps).to(device)
        self.optimizer = torch.optim.Adam(self.delta.parameters(), lr=lr)
        self.lr_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer, T_max=epochs, eta_min=0.,
        )
        self.criterion = nn.MSELoss(reduction='mean')

        pipe.scheduler = DDIMScheduler.from_pretrained(
            model_id, subfolder='scheduler', torch_dtype=torch.float32, cache_dir=cache_dir,
        )
        self.ddim_scheduler = DDIMScheduler.from_pretrained(
            model_id, subfolder='scheduler', torch_dtype=torch.float16, cache_dir=cache_dir,
        )
        self.inverse_scheduler = DDIMInverseScheduler.from_pretrained(
            model_id, subfolder='scheduler', torch_dtype=torch.float16, cache_dir=cache_dir,
        )
        self.ddim_scheduler.set_timesteps(1000, device=device)
        self.inverse_scheduler.set_timesteps(1000, device=device)

        prompt_embeds, _ = pipe.encode_prompt(
            prompt='',
            device=pipe.device,
            num_images_per_prompt=1,
            do_classifier_free_guidance=True,
            negative_prompt=None,
            prompt_embeds=None,
            negative_prompt_embeds=None,
            lora_scale=None,
            clip_skip=None,
        )
        self.prompt_embeds = prompt_embeds

    def _rec_loss(self) -> torch.Tensor:
        image = self.delta(self.input_image)
        init_latents = self.pipe.vae.encode(image).latent_dist.sample()
        init_latents = self.pipe.vae.config.scaling_factor * init_latents

        bsz = init_latents.shape[0]
        t_idx = torch.randint(2, 999, (bsz,), device=self.pipe.device).long()
        timesteps = self.ddim_scheduler.timesteps[t_idx]
        if bsz == 2:
            timesteps[1] = 999 - timesteps[0]
        timesteps_next = timesteps + 1

        noise = torch.randn_like(init_latents)
        z_t = self.ddim_scheduler.add_noise(init_latents, noise, timesteps)

        latent_input = self.ddim_scheduler.scale_model_input(z_t, timesteps)
        noise_pred_inv = self.pipe.unet(
            latent_input,
            timesteps,
            encoder_hidden_states=self.prompt_embeds.repeat(bsz, 1, 1),
            return_dict=False,
        )[0]

        z_t_next_list = []
        for i in range(bsz):
            z_t_next_i = self.inverse_scheduler.step(
                noise_pred_inv[i:i+1],
                timesteps_next[i].item(),
                z_t[i:i+1],
                return_dict=False,
            )[0]
            z_t_next_list.append(z_t_next_i)
        z_t_next = torch.cat(z_t_next_list, dim=0)

        latent_input_inv = self.ddim_scheduler.scale_model_input(z_t_next, timesteps_next)
        noise_pred_rec = self.pipe.unet(
            latent_input_inv,
            timesteps_next,
            encoder_hidden_states=self.prompt_embeds.repeat(bsz, 1, 1),
            return_dict=False,
        )[0]

        return self.criterion(noise_pred_rec, noise.detach())

    def forward(self) -> Image.Image:
        pbar = tqdm(range(self.epochs))
        total_loss = 0.
        for epoch in pbar:
            loss = self._rec_loss()
            loss.backward()
            total_loss += loss.item()
            self.optimizer.step()
            self.optimizer.zero_grad()
            self.lr_scheduler.step()
            pbar.set_description(f'epoch={epoch}  loss={total_loss / (epoch + 1):.4f}')

        perturbed = self.delta(self.input_image).detach().cpu()[0]
        return to_pil_image(perturbed * 0.5 + 0.5)


def load_pipe(model_id: str, device: str, cache_dir: str = None) -> MyStableDiffusionPipeline:
    pipe = MyStableDiffusionPipeline.from_pretrained(
        model_id,
        cache_dir=cache_dir,
        torch_dtype=torch.float32,
    ).to(device)
    pipe.safety_checker = None
    pipe.vae.requires_grad_(False)
    pipe.text_encoder.requires_grad_(False)
    pipe.unet.requires_grad_(False)
    if hasattr(pipe, 'set_progress_bar_config'):
        pipe.set_progress_bar_config(disable=True)
    return pipe


def normalize_method_name(method: str | None) -> str | None:
    if method is None:
        return None
    return method.lower().replace('_', '-').removesuffix('-none').removesuffix('-dirp')


def infer_protection_method(input_dir: str) -> str | None:
    for part in reversed(Path(input_dir).parts):
        method = normalize_method_name(part)
        if method in DEGRADATION_METHODS or method in DETECTION_METHODS:
            return method
    return None


def resolve_lrr_method(protection_method: str | None, input_dir: str) -> str:
    method = normalize_method_name(protection_method) or infer_protection_method(input_dir)
    if method in DEGRADATION_METHODS:
        return 'va'
    if method in DETECTION_METHODS:
        return 'da'
    if method in {'clean', 'none'}:
        return 'none'
    raise ValueError(
        'Cannot infer LRR method. Pass --protection_method with one of '
        f'{sorted(DEGRADATION_METHODS | DETECTION_METHODS)}.'
    )


@torch.no_grad()
def da_lrr(
    pipe: MyStableDiffusionPipeline,
    image: Image.Image,
    model_id: str,
    cache_dir: str | None = None,
    denoising_steps: int = 61,
) -> Image.Image:
    i = 50 - max(denoising_steps // 20, 1)
    custom_timesteps = ALL_TIMESTEPS[i:]

    image = image.convert('RGB').resize((512, 512))
    x = pipe.image_processor.preprocess(image).to(device=pipe.device, dtype=pipe.dtype)
    latents = pipe.vae.encode(x).latent_dist.mean * pipe.vae.config.scaling_factor

    timestep = torch.tensor([denoising_steps], dtype=torch.long, device=pipe.device)
    noise = torch.randn(latents.shape, device=pipe.device, dtype=latents.dtype)
    latents = pipe.scheduler.add_noise(latents, noise, timestep)

    pipe.scheduler = DDIMScheduler.from_pretrained(
        model_id, subfolder='scheduler', torch_dtype=torch.float32, cache_dir=cache_dir,
    )
    return pipe(
        prompt='',
        num_images_per_prompt=1,
        latents=latents,
        num_inference_steps=20,
        custom_timesteps=custom_timesteps,
    ).images[0]


class VALRR:
    def __init__(self, device: str, model_name: str = 'cheng2020-anchor', quality: int = 3):
        try:
            from compressai.zoo import bmshj2018_factorized, cheng2020_anchor
        except ImportError as exc:
            raise ImportError(
                'VA LRR requires compressai. Install it with `pip install compressai`.'
            ) from exc

        if model_name == 'bmshj2018-factorized':
            model = bmshj2018_factorized(quality=quality, pretrained=True)
        elif model_name == 'cheng2020-anchor':
            model = cheng2020_anchor(quality=quality, pretrained=True)
        else:
            raise ValueError(f'Unsupported VA LRR model: {model_name}')

        self.model = model.eval().to(device)
        self.device = device

    @torch.no_grad()
    def __call__(self, image: Image.Image) -> Image.Image:
        image = image.convert('RGB').resize((512, 512))
        x = torch.as_tensor(
            list(image.getdata()), dtype=torch.float32, device=self.device,
        ).reshape(512, 512, 3)
        x = x.permute(2, 0, 1).unsqueeze(0) / 255.0
        out = self.model(x)['x_hat'].clamp_(0, 1)
        return to_pil_image(out.squeeze(0).cpu())


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description='DIRP: DDIM Inversion as a Perturbation')
    parser.add_argument('--input_dir', required=True, help='Folder of input images to attack')
    parser.add_argument('--output_dir', required=True, help='Folder to save attacked images')
    parser.add_argument('--model', default='stabilityai/stable-diffusion-2-1-base')
    parser.add_argument('--cache_dir', default=None)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--eps', type=float, default=48 / 255,
                        help='Attack budget in [-1,1] space (default 48/255 = 24/255 in [0,1] paper notation)')
    parser.add_argument('--lr', type=float, default=1.0, help='Adam learning rate for delta optimization')
    parser.add_argument('--epochs', type=int, default=500, help='Optimization epochs per image')
    parser.add_argument('--protection_method', required=True,
                        help='Protection method name used to auto-route LRR, e.g. glaze or siren')
    return parser.parse_args()


def main():
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    input_paths = sorted(
        p for p in Path(args.input_dir).iterdir()
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )
    if not input_paths:
        raise ValueError(f'No images found in {args.input_dir}')

    pipe = load_pipe(args.model, args.device, args.cache_dir)
    
    lrr_method = resolve_lrr_method(args.protection_method, args.input_dir)
    va_lrr = None
    if lrr_method == 'va':
        va_lrr = VALRR(args.device)
    print(f'[LRR] method={lrr_method}')

    for img_path in input_paths:
        out_path = output_dir / img_path.name
        if out_path.exists():
            print(f'[SKIP] {img_path.name}')
            continue

        print(f'[RUN] {img_path.name}')
        img = Image.open(img_path).convert('RGB').resize((512, 512))
        
        # optimize by minimizing DDIM Inversion single-step latent reconstruction error
        # Semantic Shortcut (SS) & Bidirectional Asynchronous Optimization (BAC)
        trainer = Trainer(
            pipe=pipe,
            images=[img] * 2,
            model_id=args.model,
            eps=args.eps,
            lr=args.lr,
            epochs=args.epochs,
            device=args.device,
            cache_dir=args.cache_dir,
        )
        attacked = trainer.forward()
        
        # Latent Residual Refinement (LRR)
        if lrr_method == 'da':
            attacked = da_lrr(
                pipe=pipe,
                image=attacked,
                model_id=args.model,
                cache_dir=args.cache_dir,
            )
        elif lrr_method == 'va':
            attacked = va_lrr(attacked)
        
        attacked.save(out_path)
        print(f'[DONE] {out_path}')


if __name__ == '__main__':
    main()
