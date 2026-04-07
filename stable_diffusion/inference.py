import torch
import torchvision.utils as vutils
from stable_diffusion.autoencoder.vqvae import VQVAE
from stable_diffusion.latent_diffusion import LatentDiffusion
from ddpm.u_net import UNet
from ddpm.noise_scheduler import NoiseScheduler
from config import LDM_MNIST
import os
from datetime import datetime


def inference(vqvae_path: str, ldm_path: str, n_samples: int = 16, use_ddim:bool = False):
    cfg = LDM_MNIST
    device = cfg.device

    # 1. Charger le VQVAE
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

    # 2. Charger le UNet
    model = UNet(
        in_ch=cfg.unet.in_ch,
        out_ch=cfg.unet.out_ch,
        channels=cfg.unet.channels,
        has_attn=cfg.unet.has_attn,
        dim_time=cfg.unet.dim_time,
        groups=cfg.unet.groups,
    ).to(device)
    model.load_state_dict(torch.load(ldm_path, map_location=device))

    # 3. Scheduler + LDM
    scheduler = NoiseScheduler(
        T=cfg.scheduler.T,
        beta_start=cfg.scheduler.beta_start,
        beta_end=cfg.scheduler.beta_end,
        device=device
    )
    ldm = LatentDiffusion(model=model, autoencoder=vqvae, scheduler=scheduler, device=device)

    # Générer
    # latent_shape = (latent_ch, img_size//8, img_size//8)
    # MNIST 32x32 → latent (4, 4, 4)
    factor = 2 ** (len(cfg.vqvae.channels) - 1)
    latent_shape = (cfg.vqvae.embedding_dim, cfg.data.img_size // factor, cfg.data.img_size // factor)
    if use_ddim :
        images = ldm.sample_ddim(n_samples=n_samples, latent_shape=latent_shape, num_steps=100, eta=0.0)
    else : 
        images = ldm.sample(n_samples=n_samples, latent_shape=latent_shape)
    # images : (N, C, H, W) dans [0, 1]

    # Sauvegarder une grille
    os.makedirs("results", exist_ok=True)
    timestamp = datetime.now().strftime("%m%d_%H%M")
    save_path = f"results/output_ddim_{use_ddim}_{timestamp}.png"
    vutils.save_image(images, save_path, nrow=4, normalize=False)
    print(f"Images sauvegardées dans {save_path}")


if __name__ == "__main__":
    inference(vqvae_path="save_model/vqvae.pth", ldm_path="save_model/ldm_class_mnist.pth", n_samples=16, use_ddim = False)
