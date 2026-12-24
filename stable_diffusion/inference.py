import torch
import torchvision.utils as vutils
from stable_diffusion.autoencoder.vqvae import VQVAE
from stable_diffusion.utils.latent_scale import ScaledAutoencoder
from stable_diffusion.latent_diffusion import LatentDiffusion
from ddpm.u_net import UNet
from ddpm.noise_scheduler import NoiseScheduler
from config_loader import load_config
import os
from datetime import datetime


def inference(cfg: dict, vqvae_path: str, ldm_path: str, n_samples: int = 16, use_ddim: bool = False):
    device = cfg["device"]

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
    vqvae = ScaledAutoencoder(vqvae, cfg["latent_scale"]["vqvae"])

    model = UNet(
        in_ch=cfg["unet"]["in_ch"],
        out_ch=cfg["unet"]["out_ch"],
        channels=cfg["unet"]["channels"],
        has_attn=cfg["unet"]["has_attn"],
        dim_time=cfg["unet"]["dim_time"],
        groups=cfg["unet"]["groups"],
    ).to(device)
    model.load_state_dict(torch.load(ldm_path, map_location=device))

    scheduler = NoiseScheduler(
        T=cfg["scheduler"]["T"],
        beta_start=cfg["scheduler"]["beta_start"],
        beta_end=cfg["scheduler"]["beta_end"],
        device=device,
    )
    ldm = LatentDiffusion(model=model, autoencoder=vqvae, scheduler=scheduler, device=device)

    
    factor = 2 ** (len(cfg["vqvae"]["channels"]) - 1)
    latent_shape = (cfg["vqvae"]["embedding_dim"], cfg["data"]["img_size"] // factor, cfg["data"]["img_size"] // factor) # (latent_ch, img_size//8, img_size//8)
    if use_ddim:
        images = ldm.sample_ddim(n_samples=n_samples, latent_shape=latent_shape, num_steps=cfg["ddim"]["num_steps"], eta=cfg["ddim"]["eta"])
    else:
        images = ldm.sample(n_samples=n_samples, latent_shape=latent_shape)
    # images : (N, C, H, W) dans [0, 1]

    os.makedirs("results", exist_ok=True)
    timestamp = datetime.now().strftime("%m%d_%H%M")
    save_path = f"results/output_ddim_{use_ddim}_{timestamp}.png"
    vutils.save_image(images, save_path, nrow=4, normalize=False)
    print(f"Images sauvegardées dans {save_path}")


if __name__ == "__main__":
    cfg = load_config("config.yaml")
    inference(cfg, vqvae_path=cfg["paths"]["vqvae_ckpt"], ldm_path=cfg["paths"]["ldm_ckpt"], n_samples=16, use_ddim=False)