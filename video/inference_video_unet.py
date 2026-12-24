from datetime import datetime
import torch
from config_loader import load_config
from ddpm.noise_scheduler import NoiseScheduler
from ddpm.u_net import UNet
from stable_diffusion.autoencoder.vae import load_vae
from stable_diffusion.utils.latent_scale import ScaledAutoencoder
from video.temporal_layers import VideoUNet
from video.video_diffusion import VideoDiffusion, save_videos


def inference_video_unet(cfg: dict, vae_path: str, video_unet_path: str, n_samples: int = 4):
    device = cfg["device"]

    model = VideoUNet(UNet(**cfg["video_unet"])).to(device)
    ckpt = torch.load(video_unet_path, map_location=device)
    model.load_state_dict(ckpt["video_unet"])
    vae = ScaledAutoencoder(load_vae(cfg, vae_path), ckpt["latent_scale"])

    scheduler = NoiseScheduler(
        T=cfg["scheduler"]["T"],
        beta_start=cfg["scheduler"]["beta_start"],
        beta_end=cfg["scheduler"]["beta_end"],
        device=device,
    )
    diffusion = VideoDiffusion(model, vae, scheduler, device)

    size = cfg["video"]["img_size"] // 2 ** (len(cfg["vae"]["channels"]) - 1)
    videos = diffusion.sample(
        n_samples=n_samples,
        latent_shape=(cfg["video"]["num_frames"], cfg["vae"]["latent_ch"], size, size),
        num_steps=cfg["ddim"]["num_steps"],
        eta=cfg["ddim"]["eta"],
    )  # (n, F, 1, H, W)

    save_videos(videos, f"results/video_unet_{datetime.now().strftime('%m%d_%H%M')}")
    return videos


if __name__ == "__main__":
    cfg = load_config("config.yaml")
    inference_video_unet(cfg, vae_path=cfg["paths"]["vae_video_ckpt"], video_unet_path=cfg["paths"]["video_unet_ckpt"])
