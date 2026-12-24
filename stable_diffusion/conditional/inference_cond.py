import torch
import torchvision.utils as vutils
from stable_diffusion.autoencoder.vqvae import VQVAE
from stable_diffusion.utils.latent_scale import ScaledAutoencoder
from stable_diffusion.conditional.latent_diffusion_cond import LatentDiffusionConditional
from stable_diffusion.conditional.u_net_cond import UNetConditional
from ddpm.noise_scheduler import NoiseScheduler
from config_loader import load_config
import os
from datetime import datetime


def inference_conditional(
        cfg: dict,
        vqvae_path: str,
        ldm_path: str,
        classes: list = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9],
        n_per_class: int = 4,
        guidance_scale: float = 5.0
):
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

    model = UNetConditional(
        in_ch=cfg["unet"]["in_ch"],
        out_ch=cfg["unet"]["out_ch"],
        channels=cfg["unet"]["channels"],
        has_attn=cfg["unet"]["has_attn"],
        dim_time=cfg["unet"]["dim_time"],
        groups=cfg["unet"]["groups"],
        use_skip_connections=cfg["unet"]["skip_connection"],
        use_time_embedding=cfg["unet"]["time_embedding"],
        num_classes=cfg["unet"]["num_classes"],
        img_cond=cfg["unet"]["img_cond"],
        img_cond_input_ch=cfg["unet"]["img_cond_input_ch"],
        img_cond_output_ch=cfg["unet"]["img_cond_output_ch"],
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
        autoencoder=vqvae,
        scheduler=scheduler,
        device=device,
    )

    # Générer n_per_class images pour chaque classe
    factor = 2 ** (len(cfg["vqvae"]["channels"]) - 1)
    latent_shape = (cfg["vqvae"]["embedding_dim"], cfg["data"]["img_size"] // factor, cfg["data"]["img_size"] // factor)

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
    save_path = f"results/output_cond_{timestamp}.png"
    vutils.save_image(all_images, save_path, nrow=n_per_class, normalize=False)
    print(f"Images sauvegardées : {save_path}")


if __name__ == "__main__":
    cfg = load_config("config.yaml")
    inference_conditional(
        cfg=cfg,
        vqvae_path=cfg["paths"]["vqvae_ckpt"],
        ldm_path=cfg["paths"]["ldm_cond_ckpt"],
        classes=[0, 1, 2, 3, 4, 5, 6, 7, 8, 9],
        n_per_class=4,
        guidance_scale=5.0,
    )