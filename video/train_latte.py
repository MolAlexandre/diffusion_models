import os
import torch
import torch.nn as nn
from torch.optim import Adam
from torch.amp import autocast, GradScaler
from tqdm import tqdm
from config_loader import load_config
from dataset import get_dataloader
from ddpm.noise_scheduler import NoiseScheduler
from stable_diffusion.autoencoder.vae import load_vae
from stable_diffusion.utils.ema import EMA
from stable_diffusion.utils.latent_scale import ScaledAutoencoder, measure_latent_scale
from video.latte import Latte
from video.moving_mnist import frames_config, get_video_dataloader
from video.video_diffusion import VideoDiffusion


def train_latte(cfg: dict, vae_path: str, save_path: str = "latte.pth"):
    torch.manual_seed(cfg["seed"])
    device = cfg["device"]
    train = cfg["train_latte"]
    num_images = train["num_images"]
    print(f"Device : {device}")

    vae = load_vae(cfg, vae_path)
    latent_scale = measure_latent_scale(vae, get_dataloader(frames_config(cfg)["data"]), device)
    vae = ScaledAutoencoder(vae, latent_scale)

    # Chaque élément : un clip de F images, puis num_images images isolées, prises dans d'autres vidéos
    dataloader = get_video_dataloader(cfg, train["batch_size"], cfg["video"]["num_frames"], num_images)

    latte = Latte(**cfg["latte"], num_frames=cfg["video"]["num_frames"]).to(device)
    print(f"Paramètres : {sum(p.numel() for p in latte.parameters()) / 1e6:.1f} M")

    scheduler = NoiseScheduler(
        T=cfg["scheduler"]["T"],
        beta_start=cfg["scheduler"]["beta_start"],
        beta_end=cfg["scheduler"]["beta_end"],
        device=device,
    )
    diffusion = VideoDiffusion(latte, vae, scheduler, device)

    optimizer = Adam(latte.parameters(), lr=train["lr"])
    ema = EMA(latte, decay=train["ema_decay"])

    use_amp = device == "cuda"
    dtype = torch.bfloat16 if use_amp and torch.cuda.is_bf16_supported(including_emulation=False) else torch.float16
    scaler = GradScaler("cuda", enabled=use_amp and dtype == torch.float16)  # inutile en bfloat16

    for epoch in range(train["epochs"]):
        latte.train()
        total_loss = []

        for step, (video, labels) in enumerate(tqdm(dataloader, desc=f"Epoch: {epoch+1}/{train['epochs']}")):
            video = video.to(device, non_blocking=True)  # (B, F + num_images, 1, H, W)
            labels = labels.to(device, non_blocking=True)  # (B, F + num_images, num_digits)

            with autocast(device_type=device, dtype=dtype, enabled=use_amp):
                loss = diffusion.compute_loss(video, labels, train["p_uncond"], num_images=num_images)
            scaler.scale(loss / train["accum_steps"]).backward()
            total_loss.append(loss.item())

            if (step + 1) % train["accum_steps"] == 0:
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(latte.parameters(), train["grad_clip"])
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                ema.update()

        print(f"Epoch {epoch+1} | Latte loss: {sum(total_loss)/len(total_loss):.4f}")

    torch.save({"latte": ema.state_dict(), "latent_scale": latent_scale}, save_path)
    print(f"Poids Latte sauvegardés : {save_path}")


if __name__ == "__main__":
    cfg = load_config("config.yaml")
    os.makedirs(cfg["paths"]["save_dir"], exist_ok=True)
    train_latte(cfg, vae_path=cfg["paths"]["vae_video_ckpt"], save_path=cfg["paths"]["latte_ckpt"])
