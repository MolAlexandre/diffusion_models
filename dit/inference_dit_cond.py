import torch
import torchvision.utils as vutils
from stable_diffusion.autoencoder.vae import VAE
from stable_diffusion.utils.latent_scale import ScaledAutoencoder
from stable_diffusion.conditional.latent_diffusion_cond import LatentDiffusionConditional
from dit.DiT import DiT
from ddpm.noise_scheduler import NoiseScheduler
from config_loader import load_config
import os
from datetime import datetime


def inference_conditional(
        cfg: dict,
        vae_path: str,
        ldm_path: str,
        classes: list = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9],
        n_per_class: int = 4,
        guidance_scale: float = 5.0,
):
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
        use_class= cfg["dit"]["use_class"],
        num_classes= cfg["dit"]["num_classes"],
        ).to(device)
    
    model.load_state_dict(torch.load(ldm_path, map_location=device))

    scheduler = NoiseScheduler(
        T=cfg["scheduler"]["T"],
        beta_start=cfg["scheduler"]["beta_start"],
        beta_end=cfg["scheduler"]["beta_end"],
        device=device,
    )
    ldm = LatentDiffusionConditional(
        model=model,
        autoencoder=vae,
        scheduler=scheduler,
        device=device,
    )

    # Générer n_per_class images pour chaque classe
    factor = 2 ** (len(cfg["vae"]["channels"]) - 1)
    latent_shape = (cfg["vae"]["latent_ch"], cfg["data"]["img_size"] // factor, cfg["data"]["img_size"] // factor)

    all_images = []
    for cls in classes:
        class_label = torch.full((n_per_class,), cls, dtype=torch.long, device=device)
        images = ldm.sample(
            n_samples=n_per_class,
            latent_shape=latent_shape,
            class_label=class_label,
            guidance_scale=guidance_scale,
        )
        all_images.append(images)  # (n_per_class, C, H, W)

    all_images = torch.cat(all_images, dim=0)  # (n_classes * n_per_class, C, H, W)

    os.makedirs("results", exist_ok=True)
    timestamp = datetime.now().strftime("%m%d_%H%M")
    save_path = f"results/dit_cond_{timestamp}.png"
    vutils.save_image(all_images, save_path, nrow=n_per_class, normalize=False)
    print(f"Images sauvegardées : {save_path}")


if __name__ == "__main__":
    cfg = load_config("config.yaml")
    inference_conditional(
        cfg=cfg,
        vae_path=cfg["paths"]["vae_ckpt"],
        ldm_path=cfg["paths"]["dit_ckpt"],
        classes=[0, 1, 2, 3, 4, 5, 6, 7, 8, 9],
        n_per_class=4,
        guidance_scale=5.0,
    )