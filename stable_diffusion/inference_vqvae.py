import torch
import torchvision.utils as vutils
from stable_diffusion.autoencoder.vqvae import VQVAE
from dataset import get_dataloader
from config_loader import load_config
import os
from datetime import datetime


def inference_vqvae(cfg: dict, vqvae_path: str, n_samples: int = 8):
    device = cfg["device"]
    print(f"Device : {device}")

    vqvae = VQVAE(
        img_ch=cfg["vqvae"]["img_ch"],
        latent_ch=cfg["vqvae"]["latent_ch"],
        channels=cfg["vqvae"]["channels"],
        has_attn=cfg["vqvae"]["has_attn"],
        groups=cfg["vqvae"]["groups"],
        codebook_size=cfg["vqvae"]["codebook_size"],
        embedding_dim=cfg["vqvae"]["embedding_dim"],
        beta=cfg["vqvae"]["beta"],
    ).to(device)
    vqvae.load_state_dict(torch.load(vqvae_path, map_location=device))
    vqvae.eval()

    dataloader = get_dataloader(cfg["data"])
    x0, _ = next(iter(dataloader))
    x0 = x0[:n_samples].to(device)

    with torch.no_grad():
        x_recon, _, _ = vqvae(x0)

    x0_vis = (x0.clamp(-1, 1) + 1) / 2
    x_recon_vis = (x_recon.clamp(-1, 1) + 1) / 2

    diff = (x0_vis - x_recon_vis).abs()
    diff = diff / diff.max()

    grid = vutils.make_grid(
        torch.cat([x0_vis, x_recon_vis, diff], dim=0),
        nrow=n_samples,
        padding=2,
        normalize=False,
    )

    os.makedirs("results", exist_ok=True)
    timestamp = datetime.now().strftime("%m%d_%H%M")
    save_path = f"results/vqvae_recon_{timestamp}.png"
    vutils.save_image(grid, save_path)
    print(f"Résultats sauvegardés : {save_path}")
    print(f"Grille : originaux | reconstructions | différence")


if __name__ == "__main__":
    cfg = load_config("config.yaml")
    inference_vqvae(cfg, vqvae_path=cfg["paths"]["vqvae_ckpt"], n_samples=8)