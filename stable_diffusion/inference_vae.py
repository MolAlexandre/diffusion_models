import torch
import torchvision.utils as vutils
from stable_diffusion.autoencoder.vae import VAE
from dataset import get_dataloader
from config_loader import load_config
import os
from datetime import datetime


def inference_vae(cfg: dict, vae_path: str, n_samples: int = 8):
    device = cfg["device"]
    print(f"Device : {device}")

    # Instanciation VAE à partir du YAML
    vae = VAE(
        img_ch=cfg["vae"]["img_ch"],
        latent_ch=cfg["vae"]["latent_ch"],
        channels=cfg["vae"]["channels"],
        has_attn=cfg["vae"]["has_attn"],
        groups=cfg["vae"]["groups"],
        dim_time=cfg["vae"]["dim_time"],
    ).to(device)

    vae.load_state_dict(torch.load(vae_path, map_location=device))
    vae.eval()

    # Dataloader
    dataloader = get_dataloader(cfg["data"])
    x0, _ = next(iter(dataloader))
    x0 = x0[:n_samples].to(device)

    with torch.no_grad():
        x_recon, mu, log_var = vae(x0)

    # Ramener les images dans [0,1] si tu es en [-1,1]
    x0_vis = (x0.clamp(-1, 1) + 1) / 2
    x_recon_vis = (x_recon.clamp(-1, 1) + 1) / 2

    # Carte de différence
    diff = (x0_vis - x_recon_vis).abs()
    if diff.max() > 0:
        diff = diff / diff.max()

    # Grille : originaux | reconstructions | différences
    grid = vutils.make_grid(
        torch.cat([x0_vis, x_recon_vis, diff], dim=0),
        nrow=n_samples,
        padding=2,
        normalize=False,
    )

    os.makedirs("results", exist_ok=True)
    timestamp = datetime.now().strftime("%m%d_%H%M")
    save_path = f"results/vae_recon_{timestamp}.png"
    vutils.save_image(grid, save_path)
    print(f"Résultats sauvegardés : {save_path}")

if __name__ == "__main__":
    cfg = load_config("config.yaml")
    inference_vae(cfg, vae_path=cfg["paths"]["vae_ckpt"], n_samples=8)