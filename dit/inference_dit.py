import torch
import torchvision.utils as vutils
from stable_diffusion.autoencoder.vae import VAE
from stable_diffusion.utils.latent_scale import ScaledAutoencoder
from stable_diffusion.latent_diffusion import LatentDiffusion
from dit.DiT import DiT
from ddpm.noise_scheduler import NoiseScheduler
from config_loader import load_config
import os
from datetime import datetime


def inference(cfg: dict, vae_path: str, ldm_path: str, n_samples: int = 8, use_ddim: bool = False):
    device = cfg["device"]

    vae = VAE(
        img_ch = cfg["vae"]["img_ch"],
        latent_ch = cfg["vae"]["latent_ch"],
        channels = cfg["vae"]["channels"],
        has_attn = cfg["vae"]["has_attn"],
        groups = cfg["vae"]["groups"],
    ).to(device)
    vae.load_state_dict(torch.load(vae_path, map_location=device))
    vae.eval()
    vae = ScaledAutoencoder(vae, cfg["latent_scale"]["vae"])

    model = DiT(
        embed_dim = cfg["dit"]["embed_dim"],
        num_dit_block = cfg["dit"]["num_blocks"],
        num_heads = cfg["dit"]["num_heads"],
        H_latent = cfg["dit"]["H_latent"],
        W_latent = cfg["dit"]["W_latent"],
        patch_h = cfg["dit"]["patch_h"],
        patch_w = cfg["dit"]["patch_w"],
        ch_latent = cfg["dit"]["ch_latent"],
        embed_time = cfg["dit"]["embed_time"],
        use_class = cfg["dit"]["use_class"],      # même architecture que train_dit.py
        num_classes = cfg["dit"]["num_classes"],
    ).to(device)
    model.load_state_dict(torch.load(ldm_path, map_location=device))

    scheduler = NoiseScheduler(
        T=cfg["scheduler"]["T"],
        beta_start=cfg["scheduler"]["beta_start"],
        beta_end=cfg["scheduler"]["beta_end"],
        device=device,
    )
    ldm = LatentDiffusion(model=model, autoencoder=vae, scheduler=scheduler, device=device)

    
    factor = 2 ** (len(cfg["vae"]["channels"]) - 1)
    latent_shape = (cfg["vae"]["latent_ch"], cfg["data"]["img_size"] // factor, cfg["data"]["img_size"] // factor)
    if use_ddim:
        images = ldm.sample_ddim(n_samples=n_samples, latent_shape=latent_shape, num_steps=cfg["ddim"]["num_steps"], eta=cfg["ddim"]["eta"])
    else:
        images, z_vis = ldm.sample_with_latent(n_samples=n_samples, latent_shape=latent_shape)
    # images : (N, C, H, W) dans [0, 1]

    import torch.nn.functional as F

    grid_rows = images
    if not use_ddim:    # sample_ddim ne renvoie pas le latent
        H, W = images.shape[2], images.shape[3]
        z_vis_up = F.interpolate(z_vis, size=(H, W), mode="nearest")
        grid_rows = torch.cat([z_vis_up, images], dim=0)  # (2*N, C, H, W)

    os.makedirs("results", exist_ok=True)
    timestamp = datetime.now().strftime("%m%d_%H%M")
    save_path = f"results/output_ddim_{use_ddim}_{timestamp}.png"
    vutils.save_image(grid_rows, save_path, nrow=n_samples)
    print(f"Images sauvegardées dans {save_path}")


if __name__ == "__main__":
    cfg = load_config("config.yaml")
    inference(cfg, vae_path=cfg["paths"]["vae_ckpt"], ldm_path=cfg["paths"]["dit_ckpt"], n_samples=16, use_ddim=False)