import torch
from torch.optim import Adam
from tqdm import tqdm
from config_loader import load_config
from dataset import get_dataloader
from ddpm.noise_scheduler import NoiseScheduler
from ddpm.u_net import UNet
from stable_diffusion.autoencoder.vqvae import VQVAE
from stable_diffusion.utils.latent_scale import ScaledAutoencoder
from controlNet.controlnet import ControlNet
from controlNet.diffusion import LDMControlNet
from stable_diffusion.utils.filters import canny_filter
import os


def train_ldm_cnet(cfg: dict, unet_ckpt: str, vqvae_path: str, save_path: str = "cnet_ldm.pth"):
    device = cfg["device"]
    torch.manual_seed(cfg["seed"])

    # VQVAE gelé
    vqvae = VQVAE(
        img_ch=cfg["vqvae"]["img_ch"], latent_ch=cfg["vqvae"]["latent_ch"],
        channels=cfg["vqvae"]["channels"], has_attn=cfg["vqvae"]["has_attn"],
        groups=cfg["vqvae"]["groups"], codebook_size=cfg["vqvae"]["codebook_size"],
        embedding_dim=cfg["vqvae"]["embedding_dim"], beta=cfg["vqvae"]["beta"],
    ).to(device)
    vqvae.load_state_dict(torch.load(vqvae_path, map_location=device))
    vqvae.eval()
    for p in vqvae.parameters():
        p.requires_grad_(False)
    vqvae = ScaledAutoencoder(vqvae, cfg["latent_scale"]["vqvae"])

    unet = UNet(
        in_ch=cfg["unet"]["in_ch"], out_ch=cfg["unet"]["out_ch"],
        channels=cfg["unet"]["channels"], has_attn=cfg["unet"]["has_attn"],
        dim_time=cfg["unet"]["dim_time"], groups=cfg["unet"]["groups"],
    ).to(device)

    scheduler = NoiseScheduler(
        T=cfg["scheduler"]["T"],
        beta_start=cfg["scheduler"]["beta_start"],
        beta_end=cfg["scheduler"]["beta_end"],
        device=device
    )

    # down_sample_factor = 2^(nb niveaux VQVAE - 1)
    # LDM_MNIST : channels=[32,64,128,128] → 4 niveaux → factor=8
    factor = 2 ** (len(cfg["vqvae"]["channels"]) - 1)
    cnet = ControlNet(
        cnet_in_ch=cfg["vqvae"]["img_ch"],
        unet=unet,
        model_ckpt=unet_ckpt,
        device=device,
        down_sample_factor=factor    # hint : 32×32 → 4×4
    ).to(device)

    ldm_cnet = LDMControlNet(model=cnet, autoencoder=vqvae, scheduler=scheduler, device=device)
    optimizer = Adam(cnet.get_params(), lr=cfg["train"]["lr"])
    dataloader = get_dataloader(cfg["data"])

    for epoch in range(cfg["train"]["epochs"]):
        cnet.train()
        total_loss = []

        for x0, _ in tqdm(dataloader, desc=f"Epoch {epoch+1}/{cfg['train']['epochs']}"):
            x0 = x0.to(device)

            with torch.no_grad():
                hint = canny_filter(x0)    # [B, 1, 32, 32] pixel space

            optimizer.zero_grad()
            loss = ldm_cnet.compute_loss(x0, hint)
            loss.backward()
            optimizer.step()
            total_loss.append(loss.item())

        print(f"Epoch {epoch+1} | loss: {sum(total_loss)/len(total_loss):.4f}")

    torch.save(cnet.state_dict(), save_path)
    print(f"ControlNet LDM sauvegardé : {save_path}")


if __name__ == "__main__":
    cfg = load_config("config.yaml")
    os.makedirs(cfg["paths"]["save_dir"], exist_ok=True)
    train_ldm_cnet(
        cfg,
        unet_ckpt=cfg["paths"]["ldm_ckpt"],
        vqvae_path=cfg["paths"]["vqvae_ckpt"],
        save_path=cfg["paths"]["cnet_ldm_ckpt"]
    )