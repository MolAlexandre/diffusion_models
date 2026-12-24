from datetime import datetime
import torch
from config_loader import load_config
from ddpm.noise_scheduler import NoiseScheduler
from stable_diffusion.autoencoder.vae import load_vae
from stable_diffusion.utils.latent_scale import ScaledAutoencoder
from video.latte import Latte
from video.video_diffusion import VideoDiffusion, save_videos


def inference_latte(cfg: dict, vae_path: str, latte_path: str, digits: list[list[int]], guidance_scale: float = 3.0):
    """digits : les chiffres voulus dans chaque vidéo, par exemple [[3, 7], [0, 1]]."""
    device = cfg["device"]

    latte = Latte(**cfg["latte"], num_frames=cfg["video"]["num_frames"]).to(device)
    ckpt = torch.load(latte_path, map_location=device)
    latte.load_state_dict(ckpt["latte"])
    vae = ScaledAutoencoder(load_vae(cfg, vae_path), ckpt["latent_scale"])

    scheduler = NoiseScheduler(
        T=cfg["scheduler"]["T"],
        beta_start=cfg["scheduler"]["beta_start"],
        beta_end=cfg["scheduler"]["beta_end"],
        device=device,
    )
    diffusion = VideoDiffusion(latte, vae, scheduler, device)

    videos = diffusion.sample(
        n_samples=len(digits),
        latent_shape=(cfg["video"]["num_frames"], cfg["latte"]["ch_latent"], cfg["latte"]["H_latent"], cfg["latte"]["W_latent"]),
        num_steps=cfg["ddim"]["num_steps"],
        eta=cfg["ddim"]["eta"],
        labels=torch.tensor(digits, device=device) if cfg["latte"]["num_classes"] is not None else None,
        guidance_scale=guidance_scale,
    )  # (n, F, 1, H, W)

    save_videos(videos, f"results/latte_{datetime.now().strftime('%m%d_%H%M')}")
    return videos


if __name__ == "__main__":
    cfg = load_config("config.yaml")
    inference_latte(
        cfg,
        vae_path=cfg["paths"]["vae_video_ckpt"],
        latte_path=cfg["paths"]["latte_ckpt"],
        digits=[[0, 1], [2, 3], [4, 5], [6, 7]],    # num_digits chiffres par vidéo
        guidance_scale=3.0,
    )
