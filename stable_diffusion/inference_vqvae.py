import torch
import torchvision.utils as vutils
import torchvision.transforms as T
from stable_diffusion.autoencoder.vqvae import VQVAE
from dataset import get_dataloader
from config import LDM_CIFAR_CONDITIONAL, LDM_MNIST_CONDITIONAL
import os
from datetime import datetime


def inference_vqvae(cfg: str, vqvae_path: str, n_samples: int = 8):
    device = cfg.device
    print(f"Device : {device}")

    # ── Charger le VQVAE ────────────────────────────────────────────
    vqvae = VQVAE(
        img_ch=cfg.vqvae.img_ch,
        latent_ch=cfg.vqvae.latent_ch,
        channels=cfg.vqvae.channels,
        has_attn=cfg.vqvae.has_attn,
        groups=cfg.vqvae.groups,
        codebook_size=cfg.vqvae.codebook_size,
        embedding_dim=cfg.vqvae.embedding_dim,
        beta=cfg.vqvae.beta,
    ).to(device)
    vqvae.load_state_dict(torch.load(vqvae_path, map_location=device))
    vqvae.eval()

    # ── Récupérer un batch depuis le dataloader ──────────────────────
    dataloader = get_dataloader(cfg.data)
    x0, _ = next(iter(dataloader))
    x0 = x0[:n_samples].to(device) # (N, C, H, W) dans [-1, 1]

    # ── Encode → Decode ─────────────────────────────────────────────
    with torch.no_grad():
        x_recon, _, _ = vqvae(x0) # (N, C, H, W) dans [-1, 1]

    # ── Renormaliser [-1, 1] → [0, 1] pour visualisation ───────────
    x0_vis = (x0.clamp(-1, 1) + 1) / 2
    x_recon_vis = (x_recon.clamp(-1, 1) + 1) / 2

    # Différence absolue amplifiée pour mieux voir les erreurs
    diff = (x0_vis - x_recon_vis).abs()
    diff = diff / diff.max() # normaliser entre 0 et 1

    # ── Assembler : [originaux | reconstructions | diff] ────────────
    # Chaque rangée = n_samples images, nrow=n_samples → une ligne par type
    grid = vutils.make_grid(
        torch.cat([x0_vis, x_recon_vis, diff], dim=0),
        nrow=n_samples,
        padding=2,
        normalize=False
    )

    # ── Sauvegarder ─────────────────────────────────────────────────
    os.makedirs("results", exist_ok=True)
    timestamp = datetime.now().strftime("%m%d_%H%M")
    save_path = f"results/vqvae_recon_{timestamp}.png"
    vutils.save_image(grid, save_path)
    print(f"Résultats sauvegardés : {save_path}")
    print(f"Grille : originaux | reconstructions | différence")


if __name__ == "__main__":
    inference_vqvae(cfg = LDM_MNIST_CONDITIONAL, vqvae_path="save_model/vqvae.pth", n_samples=8)
