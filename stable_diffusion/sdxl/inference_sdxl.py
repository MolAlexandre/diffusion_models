import os
from datetime import datetime

import torch
import torchvision.utils as vutils

from config_loader import load_config
from stable_diffusion.sdxl.sdxl import build_sdxl
from stable_diffusion.text2img.text_to_image import latent_shape


def inference_sdxl(cfg: dict, vae_path: str, sdxl_path: str):
    """Le même prompt et le même bruit, avec trois descriptions : image parfaite, petite image agrandie, image recadrée."""
    device = cfg["device"]
    s = cfg["sample_text2img"]
    size = cfg["data"]["img_size"]

    pipe = build_sdxl(cfg, vae_path)
    pipe.load(sdxl_path)

    descriptions = {
        "image parfaite": [size, size, 0, 0, size, size],
        "née en 12×12": [12, 12, 0, 0, size, size],
        "recadrée de 10 pixels en haut": [size, size, 10, 0, size, size],
    }

    rows = []
    for prompt in s["prompts"]:
        for name, numbers in descriptions.items():
            torch.manual_seed(cfg["seed"])  # même bruit de départ : seule la description change
            images = pipe.sample(
                [prompt] * s["n_per_prompt"],
                latent_shape(cfg),
                num_steps=s["num_steps"],
                negative_prompt=s["negative_prompt"],
                guidance_scale=s["guidance_scale"],
                eta=s["eta"],
                micro=torch.tensor([numbers], device=device).repeat(s["n_per_prompt"], 1),
            )
            rows.append(images)
            print(f"{prompt} | {name}")

    os.makedirs("results", exist_ok=True)
    timestamp = datetime.now().strftime("%m%d_%H%M")
    save_path = f"results/output_sdxl_{timestamp}.png"
    vutils.save_image(torch.cat(rows), save_path, nrow=s["n_per_prompt"], normalize=False)
    print(f"Images sauvegardées : {save_path}")


if __name__ == "__main__":
    cfg = load_config("config.yaml")
    inference_sdxl(cfg, vae_path=cfg["paths"]["vae_ckpt"], sdxl_path=cfg["paths"]["sdxl_ckpt"])
