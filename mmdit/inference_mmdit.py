import os
from datetime import datetime
import torch
import torchvision.utils as vutils
from config_loader import load_config
from mmdit.mmdit import MMDiT
from rectified_flow.flow import RectifiedFlow
from stable_diffusion.autoencoder.vae import load_vae
from stable_diffusion.text.captions import mnist_captions
from stable_diffusion.text.clip_text import build_text_encoder
from stable_diffusion.text.tokenizer import build_tokenizer
from stable_diffusion.utils.latent_scale import ScaledAutoencoder


@torch.no_grad()
def inference_mmdit(cfg: dict, vae_path: str, mmdit_path: str, prompts: list[str], n_per_prompt: int = 4,
                    num_steps: int = 28, guidance_scale: float = 4.0):
    device = cfg["device"]

    tokenizer = build_tokenizer(cfg["text_encoder"])
    text_encoder = build_text_encoder(cfg["text_encoder"], tokenizer).to(device).eval()
    mmdit = MMDiT(**cfg["mmdit"], dim_context=text_encoder.dim, dim_pooled=text_encoder.dim_pooled).to(device)

    ckpt = torch.load(mmdit_path, map_location=device)
    mmdit.load_state_dict(ckpt["mmdit"])
    if "text_encoder" in ckpt:  # absent s'il est resté gelé
        text_encoder.load_state_dict(ckpt["text_encoder"])

    vae = ScaledAutoencoder(load_vae(cfg, vae_path), ckpt["latent_scale"])
    flow = RectifiedFlow(mmdit, vae, shift=cfg["train_mmdit"]["shift"], device=device)

    texts = [p for p in prompts for _ in range(n_per_prompt)]
    context, pooled = text_encoder(tokenizer(texts).to(device))
    context_vide, pooled_vide = text_encoder(tokenizer([""] * len(texts)).to(device))

    images = flow.sample(
        n_samples=len(texts),
        shape=(cfg["mmdit"]["ch_latent"], cfg["mmdit"]["H_latent"], cfg["mmdit"]["W_latent"]),
        num_steps=num_steps,
        guidance_scale=guidance_scale,
        cond={"context": context, "pooled": pooled},
        uncond={"context": context_vide, "pooled": pooled_vide},
    )  # (n_prompts * n_per_prompt, C, H, W)

    os.makedirs("results", exist_ok=True)
    timestamp = datetime.now().strftime("%m%d_%H%M")
    save_path = f"results/mmdit_{timestamp}.png"
    vutils.save_image(images, save_path, nrow=n_per_prompt)
    print(f"Images sauvegardées : {save_path}")
    return images


if __name__ == "__main__":
    cfg = load_config("config.yaml")
    inference_mmdit(
        cfg,
        vae_path=cfg["paths"]["vae_ckpt"],
        mmdit_path=cfg["paths"]["mmdit_ckpt"],
        prompts=mnist_captions(range(10), template=0),  # « a handwritten zero », ..., « a handwritten nine »
        n_per_prompt=4,
        guidance_scale=4.0,
    )
