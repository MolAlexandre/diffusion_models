import os
from datetime import datetime

import torch
import torchvision.utils as vutils

from config_loader import load_config
from dataset import get_dataloader
from stable_diffusion.lora import load_lora, merge_lora
from stable_diffusion.text2img.text_to_image import build_text2img, latent_shape


def inference_text2img(cfg: dict, vae_path: str, text2img_path: str, lora_path: str | None = None):
    """Le réglage est dans cfg["sample_text2img"] ; mode : "text2img" | "img2img" | "inpaint"."""
    torch.manual_seed(cfg["seed"])
    device = cfg["device"]
    s = cfg["sample_text2img"]

    pipe = build_text2img(cfg, vae_path)
    pipe.load(text2img_path)
    if lora_path is not None:
        load_lora(pipe.model, lora_path, scale=s["lora_scale"])
        merge_lora(pipe.model)
        print(f"LoRA fusionné : {lora_path}")

    options = dict(
        num_steps=s["num_steps"],
        negative_prompt=s["negative_prompt"],
        guidance_scale=s["guidance_scale"],
        eta=s["eta"],
    )
    n = s["n_per_prompt"]

    if s["mode"] == "text2img":
        prompts = [p for p in s["prompts"] for _ in range(n)]   # une ligne par prompt
        images = pipe.sample(prompts, latent_shape(cfg), **options)
    else:
        x0, _ = next(iter(get_dataloader(cfg["data"])))
        x0 = x0[:n].to(device)
        rows = [((x0 + 1) / 2).cpu()]                           # première ligne : les images de départ
        for prompt in s["prompts"]:
            if s["mode"] == "img2img":
                rows.append(pipe.img2img(x0, [prompt] * len(x0), strength=s["strength"], **options))
            else:
                mask = torch.zeros_like(x0[:, :1])
                mask[:, :, x0.shape[2] // 2:] = 1.              # on refait la moitié basse
                rows.append(pipe.inpaint(x0, mask, [prompt] * len(x0), **options))
        images = torch.cat(rows)
        n = len(x0)

    os.makedirs("results", exist_ok=True)
    timestamp = datetime.now().strftime("%m%d_%H%M")
    save_path = f"results/output_{s['mode']}_{timestamp}.png"
    vutils.save_image(images, save_path, nrow=n, normalize=False)
    print(f"Images sauvegardées : {save_path}")


if __name__ == "__main__":
    cfg = load_config("config.yaml")
    inference_text2img(
        cfg,
        vae_path=cfg["paths"]["vae_ckpt"],
        text2img_path=cfg["paths"]["text2img_ckpt"],
        lora_path=cfg["paths"]["lora_ckpt"] if cfg["sample_text2img"]["use_lora"] else None,
    )
