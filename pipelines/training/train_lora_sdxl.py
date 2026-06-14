"""
LoRA fine-tuning for Stable Diffusion XL on a folder of brand-style images.

Trains a low-rank adapter (via PEFT) on the SDXL UNet — and optionally the text
encoders — so the model learns a brand's aesthetic, bound to a *trigger token*
(e.g. "<acme-style>"). The adapter is saved in diffusers LoRA format and
registered in the shared style manifest so it can be loaded and swapped at
runtime (see `pipelines.inference.style_library`).

Captions
--------
- If a captions source is given (--captions: a .json {file: caption} map or a
  directory of <stem>.txt files), those captions are used.
- Otherwise each image gets `--caption-template` filled with the trigger token,
  e.g. "a fashion editorial photo in <acme-style> style".
- The trigger token is force-appended to any caption missing it, so the LoRA
  reliably binds the aesthetic to that token.

Run (via accelerate)
--------------------
    accelerate launch -m pipelines.training.train_lora_sdxl \
        --instance-data-dir data/raw/brands/acme \
        --brand-name acme --trigger-token "<acme-style>" \
        --output-dir models/checkpoints/acme \
        --resolution 1024 --rank 16 --train-batch-size 1 \
        --gradient-accumulation-steps 4 --learning-rate 1e-4 \
        --max-train-steps 1200 --mixed-precision fp16

Heavy deps (torch, diffusers, accelerate, peft, torchvision) are imported inside
`train()` so this module stays import-safe for tooling and unit tests.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
from pathlib import Path

from models.registry.style_manifest import StyleEntry, add_style

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s | %(levelname)-7s | %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("train_lora")

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
SDXL_BASE = "stabilityai/stable-diffusion-xl-base-1.0"
SDXL_VAE_FIX = "madebyollin/sdxl-vae-fp16-fix"
DEFAULT_TEMPLATE = "a fashion editorial photo in {token} style, high quality"


# --------------------------------------------------------------------------- #
# Caption helpers (pure-python; unit-testable without torch)
# --------------------------------------------------------------------------- #
def list_images(folder: Path) -> list[Path]:
    paths = sorted(
        p for p in folder.rglob("*") if p.suffix.lower() in IMAGE_EXTS and p.is_file()
    )
    if not paths:
        raise FileNotFoundError(f"No training images found under {folder}")
    return paths


def load_caption_source(spec: Path | None, images: list[Path]) -> dict[str, str]:
    """Return {image_name: caption} from a JSON map or a dir of .txt files."""
    if spec is None:
        return {}
    captions: dict[str, str] = {}
    if spec.is_file() and spec.suffix.lower() == ".json":
        raw = json.loads(spec.read_text(encoding="utf-8"))
        by_stem = {p.stem: p.name for p in images}
        by_name = {p.name: p.name for p in images}
        for k, v in raw.items():
            name = by_name.get(k) or by_stem.get(Path(k).stem) or Path(k).name
            captions[name] = v
    elif spec.is_dir():
        for img in images:
            txt = spec / f"{img.stem}.txt"
            if txt.exists():
                captions[img.name] = txt.read_text(encoding="utf-8").strip()
    return captions


def build_caption(
    image_name: str,
    captions: dict[str, str],
    template: str,
    trigger_token: str,
) -> str:
    """Resolve a caption, guaranteeing the trigger token is present."""
    caption = captions.get(image_name) or template.format(token=trigger_token)
    if trigger_token not in caption:
        caption = f"{caption}, {trigger_token} style"
    return caption


# --------------------------------------------------------------------------- #
# Training
# --------------------------------------------------------------------------- #
def train(args: argparse.Namespace) -> None:
    # -- heavy imports kept local -------------------------------------------- #
    import torch
    import torch.nn.functional as F
    from accelerate import Accelerator
    from accelerate.utils import set_seed
    from diffusers import (
        AutoencoderKL,
        DDPMScheduler,
        StableDiffusionXLPipeline,
        UNet2DConditionModel,
    )
    from diffusers.optimization import get_scheduler
    from diffusers.training_utils import cast_training_params
    from peft import LoraConfig, get_peft_model_state_dict
    from PIL import Image
    from torch.utils.data import Dataset
    from torchvision import transforms
    from transformers import AutoTokenizer, PretrainedConfig

    accelerator = Accelerator(
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        mixed_precision=args.mixed_precision,
    )
    if args.seed is not None:
        set_seed(args.seed)

    weight_dtype = {
        "no": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16,
    }[args.mixed_precision]

    data_dir = Path(args.instance_data_dir)
    images = list_images(data_dir)
    captions = load_caption_source(
        Path(args.captions) if args.captions else None, images
    )
    log.info("Training on %d images (%d captioned) for brand '%s' token '%s'",
             len(images), len(captions), args.brand_name, args.trigger_token)

    # -- load the two tokenizers / text encoders ---------------------------- #
    def import_text_encoder_class(subfolder: str):
        cfg = PretrainedConfig.from_pretrained(
            args.base_model, subfolder=subfolder
        )
        if cfg.architectures[0] == "CLIPTextModel":
            from transformers import CLIPTextModel

            return CLIPTextModel
        from transformers import CLIPTextModelWithProjection

        return CLIPTextModelWithProjection

    tokenizer_one = AutoTokenizer.from_pretrained(
        args.base_model, subfolder="tokenizer", use_fast=False
    )
    tokenizer_two = AutoTokenizer.from_pretrained(
        args.base_model, subfolder="tokenizer_2", use_fast=False
    )
    text_encoder_one = import_text_encoder_class("text_encoder").from_pretrained(
        args.base_model, subfolder="text_encoder"
    )
    text_encoder_two = import_text_encoder_class("text_encoder_2").from_pretrained(
        args.base_model, subfolder="text_encoder_2"
    )

    # VAE in fp32 (fp16 SDXL VAE is numerically unstable for encoding).
    vae = AutoencoderKL.from_pretrained(SDXL_VAE_FIX)
    noise_scheduler = DDPMScheduler.from_pretrained(args.base_model, subfolder="scheduler")
    unet = UNet2DConditionModel.from_pretrained(args.base_model, subfolder="unet")

    # Freeze everything; LoRA params added below are the only trainables.
    for m in (vae, text_encoder_one, text_encoder_two, unet):
        m.requires_grad_(False)

    device = accelerator.device
    vae.to(device, dtype=torch.float32)
    text_encoder_one.to(device, dtype=weight_dtype)
    text_encoder_two.to(device, dtype=weight_dtype)
    unet.to(device, dtype=weight_dtype)

    # -- attach LoRA adapters ----------------------------------------------- #
    unet_lora_config = LoraConfig(
        r=args.rank,
        lora_alpha=args.rank,
        init_lora_weights="gaussian",
        target_modules=["to_k", "to_q", "to_v", "to_out.0"],
    )
    unet.add_adapter(unet_lora_config)

    text_lora_params = []
    if args.train_text_encoder:
        text_lora_config = LoraConfig(
            r=args.rank,
            lora_alpha=args.rank,
            init_lora_weights="gaussian",
            target_modules=["q_proj", "k_proj", "v_proj", "out_proj"],
        )
        text_encoder_one.add_adapter(text_lora_config)
        text_encoder_two.add_adapter(text_lora_config)
        text_lora_params = [
            p for p in text_encoder_one.parameters() if p.requires_grad
        ] + [p for p in text_encoder_two.parameters() if p.requires_grad]

    # Keep LoRA params in fp32 for stable optimization.
    cast_training_params([unet] + (
        [text_encoder_one, text_encoder_two] if args.train_text_encoder else []
    ), dtype=torch.float32)

    unet_lora_params = [p for p in unet.parameters() if p.requires_grad]
    params_to_optimize = unet_lora_params + text_lora_params
    log.info("Trainable LoRA tensors: %d", len(params_to_optimize))

    # -- dataset ------------------------------------------------------------ #
    class BrandStyleDataset(Dataset):
        def __init__(self) -> None:
            self.images = images
            self.resolution = args.resolution
            self.flip = transforms.RandomHorizontalFlip(p=0.5)
            self.to_tensor = transforms.Compose([
                transforms.ToTensor(),
                transforms.Normalize([0.5], [0.5]),  # -> [-1, 1]
            ])

        def __len__(self) -> int:
            return len(self.images)

        def __getitem__(self, idx: int) -> dict:
            path = self.images[idx]
            img = Image.open(path).convert("RGB")
            orig_w, orig_h = img.size

            # Resize shortest side to resolution, then center-crop a square.
            img = transforms.functional.resize(
                img, self.resolution,
                interpolation=transforms.InterpolationMode.BILINEAR,
            )
            img = self.flip(img)
            crop = transforms.CenterCrop(self.resolution)
            top = max(0, (img.height - self.resolution) // 2)
            left = max(0, (img.width - self.resolution) // 2)
            img = crop(img)
            pixel_values = self.to_tensor(img)

            caption = build_caption(
                path.name, captions, args.caption_template, args.trigger_token
            )
            return {
                "pixel_values": pixel_values,
                "caption": caption,
                "original_size": (orig_h, orig_w),
                "crop_top_left": (top, left),
            }

    def collate(batch: list[dict]) -> dict:
        return {
            "pixel_values": torch.stack([b["pixel_values"] for b in batch]),
            "captions": [b["caption"] for b in batch],
            "original_sizes": [b["original_size"] for b in batch],
            "crop_top_lefts": [b["crop_top_left"] for b in batch],
        }

    dataloader = torch.utils.data.DataLoader(
        BrandStyleDataset(),
        batch_size=args.train_batch_size,
        shuffle=True,
        collate_fn=collate,
        num_workers=args.dataloader_num_workers,
    )

    # -- SDXL prompt / time-id encoding ------------------------------------- #
    def encode_prompt(captions_batch: list[str]):
        prompt_embeds_list = []
        pooled = None
        for tokenizer, text_encoder in (
            (tokenizer_one, text_encoder_one),
            (tokenizer_two, text_encoder_two),
        ):
            tok = tokenizer(
                captions_batch, padding="max_length",
                max_length=tokenizer.model_max_length, truncation=True,
                return_tensors="pt",
            ).input_ids.to(device)
            out = text_encoder(tok, output_hidden_states=True, return_dict=False)
            pooled = out[0]                # pooled comes from encoder 2
            prompt_embeds_list.append(out[-1][-2])  # penultimate hidden state
        prompt_embeds = torch.cat(prompt_embeds_list, dim=-1)
        return prompt_embeds, pooled

    def compute_time_ids(original_size, crop_top_left):
        target = (args.resolution, args.resolution)
        ids = list(original_size) + list(crop_top_left) + list(target)
        return torch.tensor([ids], device=device, dtype=weight_dtype)

    # -- optimizer / schedule ----------------------------------------------- #
    optimizer = torch.optim.AdamW(
        params_to_optimize, lr=args.learning_rate,
        betas=(0.9, 0.999), weight_decay=1e-2, eps=1e-8,
    )
    steps_per_epoch = math.ceil(len(dataloader) / args.gradient_accumulation_steps)
    if args.max_train_steps is None:
        args.max_train_steps = args.num_train_epochs * steps_per_epoch
    lr_scheduler = get_scheduler(
        args.lr_scheduler, optimizer=optimizer,
        num_warmup_steps=args.lr_warmup_steps * accelerator.num_processes,
        num_training_steps=args.max_train_steps * accelerator.num_processes,
    )

    prepared = accelerator.prepare(
        unet, optimizer, dataloader, lr_scheduler,
        *( (text_encoder_one, text_encoder_two) if args.train_text_encoder else () ),
    )
    unet, optimizer, dataloader, lr_scheduler = prepared[:4]

    # -- training loop ------------------------------------------------------ #
    global_step = 0
    num_epochs = math.ceil(args.max_train_steps / steps_per_epoch)
    log.info("Starting: %d steps over ~%d epochs", args.max_train_steps, num_epochs)

    for epoch in range(num_epochs):
        unet.train()
        if args.train_text_encoder:
            text_encoder_one.train()
            text_encoder_two.train()
        for batch in dataloader:
            with accelerator.accumulate(unet):
                pixel_values = batch["pixel_values"].to(device, dtype=torch.float32)
                # encode to latents
                latents = vae.encode(pixel_values).latent_dist.sample()
                latents = latents * vae.config.scaling_factor
                latents = latents.to(dtype=weight_dtype)

                noise = torch.randn_like(latents)
                bsz = latents.shape[0]
                timesteps = torch.randint(
                    0, noise_scheduler.config.num_train_timesteps, (bsz,),
                    device=device,
                ).long()
                noisy = noise_scheduler.add_noise(latents, noise, timesteps)

                prompt_embeds, pooled = encode_prompt(batch["captions"])
                add_time_ids = torch.cat([
                    compute_time_ids(os_, ctl)
                    for os_, ctl in zip(batch["original_sizes"], batch["crop_top_lefts"])
                ])
                added = {"text_embeds": pooled, "time_ids": add_time_ids}

                model_pred = unet(
                    noisy, timesteps, prompt_embeds,
                    added_cond_kwargs=added, return_dict=False,
                )[0]

                if noise_scheduler.config.prediction_type == "v_prediction":
                    target = noise_scheduler.get_velocity(latents, noise, timesteps)
                else:
                    target = noise
                loss = F.mse_loss(model_pred.float(), target.float(), reduction="mean")

                accelerator.backward(loss)
                if accelerator.sync_gradients:
                    accelerator.clip_grad_norm_(params_to_optimize, 1.0)
                optimizer.step()
                lr_scheduler.step()
                optimizer.zero_grad()

            if accelerator.sync_gradients:
                global_step += 1
                if global_step % args.log_every == 0:
                    log.info("step %d/%d | loss %.4f | lr %.2e",
                             global_step, args.max_train_steps, loss.item(),
                             lr_scheduler.get_last_lr()[0])
                if (args.checkpointing_steps
                        and global_step % args.checkpointing_steps == 0
                        and accelerator.is_main_process):
                    _save_adapter(args, accelerator, unet,
                                  text_encoder_one, text_encoder_two,
                                  StableDiffusionXLPipeline, get_peft_model_state_dict,
                                  suffix=f"-step{global_step}")
            if global_step >= args.max_train_steps:
                break
        if global_step >= args.max_train_steps:
            break

    # -- final save + manifest registration --------------------------------- #
    accelerator.wait_for_everyone()
    if accelerator.is_main_process:
        _save_adapter(args, accelerator, unet, text_encoder_one, text_encoder_two,
                      StableDiffusionXLPipeline, get_peft_model_state_dict)
        add_style(StyleEntry(
            name=args.brand_name,
            trigger_token=args.trigger_token,
            adapter_path=str(Path(args.output_dir)),
            base_model=args.base_model,
            rank=args.rank,
            weight=1.0,
        ), path=args.manifest)
        log.info("Registered brand style '%s' in %s", args.brand_name, args.manifest)
    accelerator.end_training()


def _save_adapter(
    args, accelerator, unet, text_encoder_one, text_encoder_two,
    pipeline_cls, get_peft_model_state_dict, suffix: str = "",
) -> None:
    """Extract LoRA layers and save in diffusers format."""
    out = Path(args.output_dir + suffix)
    out.mkdir(parents=True, exist_ok=True)
    unet_lora = get_peft_model_state_dict(accelerator.unwrap_model(unet))
    text_one = text_two = None
    if args.train_text_encoder:
        text_one = get_peft_model_state_dict(accelerator.unwrap_model(text_encoder_one))
        text_two = get_peft_model_state_dict(accelerator.unwrap_model(text_encoder_two))
    pipeline_cls.save_lora_weights(
        save_directory=str(out),
        unet_lora_layers=unet_lora,
        text_encoder_lora_layers=text_one,
        text_encoder_2_lora_layers=text_two,
    )
    log.info("Saved LoRA adapter -> %s", out)


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="LoRA fine-tune SDXL on brand-style images.")
    p.add_argument("--instance-data-dir", required=True, help="Folder of brand images.")
    p.add_argument("--brand-name", required=True, help="Style name (manifest key).")
    p.add_argument("--trigger-token", required=True, help="Token binding the style, e.g. <acme-style>.")
    p.add_argument("--output-dir", required=True, help="Where to save the adapter.")
    p.add_argument("--base-model", default=SDXL_BASE)
    p.add_argument("--captions", default=None, help="JSON map or dir of <stem>.txt.")
    p.add_argument("--caption-template", default=DEFAULT_TEMPLATE)
    p.add_argument("--manifest", default="models/registry/styles.json")
    # LoRA / optimization
    p.add_argument("--rank", type=int, default=16)
    p.add_argument("--resolution", type=int, default=1024)
    p.add_argument("--train-batch-size", type=int, default=1)
    p.add_argument("--gradient-accumulation-steps", type=int, default=4)
    p.add_argument("--learning-rate", type=float, default=1e-4)
    p.add_argument("--lr-scheduler", default="constant")
    p.add_argument("--lr-warmup-steps", type=int, default=0)
    p.add_argument("--max-train-steps", type=int, default=None)
    p.add_argument("--num-train-epochs", type=int, default=100)
    p.add_argument("--train-text-encoder", action="store_true")
    p.add_argument("--mixed-precision", default="fp16", choices=["no", "fp16", "bf16"])
    p.add_argument("--dataloader-num-workers", type=int, default=0)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--checkpointing-steps", type=int, default=0)
    p.add_argument("--log-every", type=int, default=10)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    train(args)
    return 0


if __name__ == "__main__":
    import sys

    sys.exit(main())
