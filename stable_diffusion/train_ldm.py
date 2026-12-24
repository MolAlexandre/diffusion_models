import torch
from torch.optim import Adam
from ddpm.u_net import UNet
from config_loader import load_config
from ddpm.noise_scheduler import NoiseScheduler
from dataset import get_dataloader
from stable_diffusion.latent_diffusion import LatentDiffusion
from stable_diffusion.autoencoder.vqvae import VQVAE
from stable_diffusion.autoencoder.vae import VAE
from stable_diffusion.utils.ema import EMA
from stable_diffusion.utils.latent_scale import ScaledAutoencoder
from tqdm import tqdm

def train_ldm(cfg: dict, vqvae_path: str, save_path: str = "ldm.pth"):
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

    model = UNet(
        in_ch=cfg["unet"]["in_ch"],
        out_ch=cfg["unet"]["out_ch"],
        channels=cfg["unet"]["channels"],
        has_attn=cfg["unet"]["has_attn"],
        dim_time=cfg["unet"]["dim_time"],
        groups=cfg["unet"]["groups"],
        use_skip_connections=cfg["unet"]["skip_connection"],
        use_time_embedding=cfg["unet"]["time_embedding"],
    ).to(device)

    scheduler = NoiseScheduler(
        T=cfg["scheduler"]["T"],
        beta_start=cfg["scheduler"]["beta_start"],
        beta_end=cfg["scheduler"]["beta_end"],
        device=device,
    )

    ema = EMA(model, cfg["ema"]["decay"]) if cfg["ema"]["use"] else None
    optimizer = Adam(model.parameters(), lr=cfg["train"]["lr"])
    ldm = LatentDiffusion(
        model=model,
        autoencoder=vqvae,
        scheduler=scheduler,
        device=device,
    )

    for epoch in range(cfg["train"]["epochs"]):
        model.train()
        total_loss = []

        for x0, _ in tqdm(dataloader, desc=f"Epoch: {epoch+1}/{cfg['train']['epochs']}"):
            x0 = x0.to(device)
            optimizer.zero_grad()
            loss = ldm.compute_loss(x0)
            loss.backward()
            optimizer.step()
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
    os.makedirs(cfg["paths"]["save_dir"], exist_ok=True)
    train_ldm(cfg, vqvae_path=cfg["paths"]["vqvae_ckpt"], save_path=cfg["paths"]["ldm_ckpt"])