import torch
from stable_diffusion.conditional.latent_diffusion_cond import LatentDiffusionConditional

from torch.optim import Adam
from dit.DiT import DiT
from config_loader import load_config
from ddpm.noise_scheduler import NoiseScheduler
from dataset import get_dataloader
from stable_diffusion.autoencoder.vae import VAE
from stable_diffusion.utils.ema import EMA
from stable_diffusion.utils.latent_scale import ScaledAutoencoder
from tqdm import tqdm
from torch.amp import autocast, GradScaler

def train_dit(cfg: dict, vae_path: str, save_path: str = "ldm.pth"):
    torch.manual_seed(cfg["seed"])
    device = cfg["device"]
    print(f"Device : {device}")

    vae = VAE(
        img_ch = cfg["vae"]["img_ch"],
        latent_ch = cfg["vae"]["latent_ch"],
        channels = cfg["vae"]["channels"],
        has_attn = cfg["vae"]["has_attn"],
        groups = cfg["vae"]["groups"],
    ).to(device)

    vae.load_state_dict(torch.load(vae_path, map_location=device))
    vae.eval()
    for p in vae.parameters():
        p.requires_grad = False
    vae = ScaledAutoencoder(vae, cfg["latent_scale"]["vae"])

    dataloader = get_dataloader(cfg["data"])

    dit = DiT(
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
        num_classes= cfg["dit"]["num_classes"]
    ).to(device)

    scheduler = NoiseScheduler(
        T=cfg["scheduler"]["T"],
        beta_start=cfg["scheduler"]["beta_start"],
        beta_end=cfg["scheduler"]["beta_end"],
        device=device,
    )

    ema = EMA(dit, cfg["ema"]["decay"]) if cfg["ema"]["use"] else None
    optimizer = Adam(dit.parameters(), lr=cfg["train_dit"]["lr"])
    ldm = LatentDiffusionConditional(
        model=dit,
        autoencoder=vae,
        scheduler=scheduler,
        device=device,
    )

    scaler = GradScaler("cuda")

    for epoch in range(cfg["train_dit"]["epochs"]):
        dit.train()
        total_loss = []

        for x0, class_label in tqdm(dataloader, desc=f"Epoch: {epoch+1}/{cfg['train_dit']['epochs']}"):
            x0 = x0.to(device)
            class_label = class_label.to(device)
            optimizer.zero_grad()
            with autocast(device_type="cuda", dtype=torch.float16):
                loss = ldm.compute_loss(x0, class_label, cfg["train"]["p_uncond"])
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            if ema is not None:
                ema.update()
            total_loss.append(loss.item())

        print(f"Epoch {epoch+1} | DiT loss: {sum(total_loss)/len(total_loss):.4f}")

    weights = ema.state_dict() if ema is not None else dit.state_dict()  # même format dans les deux cas
    torch.save(weights, save_path)
    print(f"Poids ldm DiT sauvegardés : {save_path}")


if __name__ == "__main__":
    import os
    cfg = load_config("config.yaml")
    os.makedirs(cfg["paths"]["save_dir"], exist_ok=True)
    train_dit(cfg, vae_path=cfg["paths"]["vae_ckpt"], save_path=cfg["paths"]["dit_ckpt"]) # dit_cond_ckpt