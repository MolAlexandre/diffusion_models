import os
import torch
import torch.nn as nn
from torch.optim import Adam
from torch.amp import autocast, GradScaler
from tqdm import tqdm
from config_loader import load_config
from dataset import get_dataloader
from ddpm.noise_scheduler import NoiseScheduler
from ddpm.u_net import UNet
from stable_diffusion.autoencoder.vae import load_vae
from stable_diffusion.utils.ema import EMA
from stable_diffusion.utils.latent_scale import ScaledAutoencoder, measure_latent_scale
from video.moving_mnist import frames_config, get_video_dataloader
from video.temporal_layers import VideoUNet
from video.video_diffusion import VideoDiffusion


def train_video_unet(cfg: dict, vae_path: str, save_path: str, unet_path: str | None = None):
    """
    Deux étapes, comme Stable Video Diffusion :
      unet_path = None : le U-Net seul, sur des images isolées (F = 1, les couches temporelles ne font rien)
      unet_path donné  : on repart de ce U-Net, et les couches temporelles apprennent le mouvement
    """
    torch.manual_seed(cfg["seed"])
    device = cfg["device"]
    train = cfg["train_video_unet"]
    stage = "image" if unet_path is None else "video"
    num_frames, batch_size = cfg["video"]["num_frames"], train["batch_size"]
    if stage == "image":
        num_frames, batch_size = 1, batch_size * num_frames  # autant d'images par batch que dans l'autre étape
    print(f"Device : {device} | étape : {stage}")

    vae = load_vae(cfg, vae_path)
    unet = UNet(**cfg["video_unet"])
    if stage == "image":
        latent_scale = measure_latent_scale(vae, get_dataloader(frames_config(cfg)["data"]), device)
    else:
        ckpt = torch.load(unet_path, map_location=device)
        unet.load_state_dict(ckpt["unet"])
        latent_scale = ckpt["latent_scale"]
    vae = ScaledAutoencoder(vae, latent_scale)
    model = VideoUNet(unet, freeze=(stage == "video" and train["freeze_unet"])).to(device)

    # En "image", on n'entraîne et on ne garde que le U-Net
    trained = model.unet if stage == "image" else model
    params = [p for p in trained.parameters() if p.requires_grad]
    print(f"Paramètres entraînés : {sum(p.numel() for p in params) / 1e6:.1f} M")

    dataloader = get_video_dataloader(cfg, batch_size, num_frames)
    scheduler = NoiseScheduler(
        T=cfg["scheduler"]["T"],
        beta_start=cfg["scheduler"]["beta_start"],
        beta_end=cfg["scheduler"]["beta_end"],
        device=device,
    )
    diffusion = VideoDiffusion(model, vae, scheduler, device)

    optimizer = Adam(params, lr=train["lr"])
    ema = EMA(trained, decay=train["ema_decay"])

    use_amp = device == "cuda"
    dtype = torch.bfloat16 if use_amp and torch.cuda.is_bf16_supported(including_emulation=False) else torch.float16
    scaler = GradScaler("cuda", enabled=use_amp and dtype == torch.float16)

    for epoch in range(train["epochs"]):
        model.train()
        total_loss = []

        for video, _ in tqdm(dataloader, desc=f"Epoch: {epoch+1}/{train['epochs']}"):
            video = video.to(device, non_blocking=True)  # (B, F, 1, H, W)
            with autocast(device_type=device, dtype=dtype, enabled=use_amp):
                loss = diffusion.compute_loss(video)
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(params, train["grad_clip"])
            scaler.step(optimizer)
            scaler.update()
            ema.update()
            total_loss.append(loss.item())

        print(f"Epoch {epoch+1} | Video U-Net loss ({stage}): {sum(total_loss)/len(total_loss):.4f}")

    name = "unet" if stage == "image" else "video_unet"
    torch.save({name: ema.state_dict(), "latent_scale": latent_scale}, save_path)
    print(f"Poids sauvegardés : {save_path}")


if __name__ == "__main__":
    cfg = load_config("config.yaml")
    paths = cfg["paths"]
    os.makedirs(paths["save_dir"], exist_ok=True)
    train_video_unet(cfg, paths["vae_video_ckpt"], save_path=paths["video_unet_image_ckpt"])
    train_video_unet(cfg, paths["vae_video_ckpt"], save_path=paths["video_unet_ckpt"], unet_path=paths["video_unet_image_ckpt"])
