import torch
import torch.nn as nn
from torch.optim import Adam
from stable_diffusion.conditional.u_net_cond import UNetConditional
from config_loader import load_config
from ddpm.noise_scheduler import NoiseScheduler
from dataset import get_dataloader
from stable_diffusion.conditional.latent_diffusion_cond import LatentDiffusionConditional
from stable_diffusion.autoencoder.vqvae import VQVAE
from stable_diffusion.autoencoder.vae import VAE
from tqdm import tqdm
from stable_diffusion.utils.filters import canny_filter
from stable_diffusion.utils.ema import EMA
from stable_diffusion.utils.latent_scale import ScaledAutoencoder
from torch.amp import autocast, GradScaler

def train_ldm_cond(cfg: dict, vqvae_path: str, save_path: str = "ldm_cond.pth"):
    torch.manual_seed(cfg["seed"])
    device = cfg["device"]
    print(f"Device : {device}")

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
    for p in vqvae.parameters():
        p.requires_grad = False
    vqvae = ScaledAutoencoder(vqvae, cfg["latent_scale"]["vqvae"])

    dataloader = get_dataloader(cfg["data"])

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

    filter_fn = None
    if cfg["unet"]["img_cond"]:
        filter_fn = canny_filter
        print(f"Filtre actif : canny")

    scheduler = NoiseScheduler(
        T=cfg["scheduler"]["T"],
        beta_start=cfg["scheduler"]["beta_start"],
        beta_end=cfg["scheduler"]["beta_end"],
        device=device,
    )

    ema = EMA(model, cfg["ema"]["decay"]) if cfg["ema"]["use"] else None
    optimizer = Adam(model.parameters(), lr=cfg["train"]["lr"])
    ldm = LatentDiffusionConditional(
        model=model,
        autoencoder=vqvae,
        scheduler=scheduler,
        device=device,
    )

    scaler = GradScaler("cuda")

    for epoch in range(cfg["train"]["epochs"]):
        model.train()
        total_loss = []

        for x0, class_label in tqdm(dataloader, desc=f"Epoch: {epoch+1}/{cfg['train']['epochs']}"):
            x0 = x0.to(device)
            class_label = class_label.to(device)
            ctrl = filter_fn(x0) if filter_fn is not None else None
            optimizer.zero_grad()
            with autocast(device_type="cuda", dtype=torch.float16):
                loss = ldm.compute_loss(x0, class_label, cfg["train"]["p_uncond"], image_cond=ctrl)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            if ema is not None:
                ema.update()
            total_loss.append(loss.item())

        print(f"Epoch {epoch+1} | LDM loss: {sum(total_loss)/len(total_loss):.4f}")

    weights = ema.state_dict() if ema is not None else model.state_dict()  # même format dans les deux cas
    torch.save(weights, save_path)
    print(f"Poids ldm Unet sauvegardés : {save_path}")


if __name__ == "__main__":
    import os
    cfg = load_config("config.yaml")
    # train(cfg, resume_from="./checkpoints/ckpt_epoch0050.pt")
    os.makedirs(cfg["paths"]["save_dir"], exist_ok=True)
    train_ldm_cond(cfg, vqvae_path=cfg["paths"]["vqvae_ckpt"], save_path=cfg["paths"]["ldm_cond_ckpt"])