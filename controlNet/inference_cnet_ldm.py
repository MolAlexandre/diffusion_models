import torch
import torchvision.utils as vutils
from ddpm.u_net import UNet
from ddpm.noise_scheduler import NoiseScheduler
from stable_diffusion.autoencoder.vqvae import VQVAE
from stable_diffusion.utils.latent_scale import ScaledAutoencoder
from controlNet.controlnet import ControlNet
from controlNet.diffusion import LDMControlNet
from stable_diffusion.utils.filters import canny_filter
from config_loader import load_config
from dataset import get_dataloader
import os
from datetime import datetime


def inference_ldm_cnet(cfg: dict, cnet_ckpt: str, vqvae_path: str, n_samples: int = 8):
    device = cfg["device"]

    vqvae = VQVAE(
        img_ch=cfg["vqvae"]["img_ch"], latent_ch=cfg["vqvae"]["latent_ch"], 
        channels=cfg["vqvae"]["channels"], has_attn=cfg["vqvae"]["has_attn"],
        groups=cfg["vqvae"]["groups"], codebook_size=cfg["vqvae"]["codebook_size"],
        embedding_dim=cfg["vqvae"]["embedding_dim"], beta=cfg["vqvae"]["beta"],
    ).to(device)
    vqvae.load_state_dict(torch.load(vqvae_path, map_location=device))
    vqvae.eval()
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

    factor = 2 ** (len(cfg["vqvae"]["channels"]) - 1)
    cnet = ControlNet(
        cnet_in_ch=cfg["vqvae"]["img_ch"],
        unet=unet,
        model_ckpt=None,
        device=device,
        down_sample_factor=factor
    ).to(device)
    cnet.load_state_dict(torch.load(cnet_ckpt, map_location=device))
    cnet.eval()

    ldm_cnet = LDMControlNet(model=cnet, autoencoder=vqvae, scheduler=scheduler, device=device)

    dataloader = get_dataloader({**cfg["data"], "num_workers": 0})
    x0, _ = next(iter(dataloader))
    x0 = x0[:n_samples].to(device)
    n_samples = len(x0)  # moins d'images si le batch est plus petit

    with torch.no_grad():
        hint = canny_filter(x0)

    # latent_shape = (embedding_dim, img_size // factor, img_size // factor)
    latent_shape = (cfg["vqvae"]["embedding_dim"], cfg["data"]["img_size"] // factor, cfg["data"]["img_size"] // factor)

    generated = ldm_cnet.sample(n_samples=n_samples, latent_shape=latent_shape, hint=hint)

    os.makedirs("results", exist_ok=True)
    timestamp = datetime.now().strftime("%m%d_%H%M")
    x0_disp = (x0.cpu() + 1) / 2
    hint_disp = (hint.cpu() + 1) / 2
    combined = torch.cat([x0_disp, hint_disp, generated], dim=0)
    vutils.save_image(combined, f"results/ldm_cnet_comparison_{timestamp}.png",
                      nrow=n_samples)
    print(f"Sauvegardé : results/ldm_cnet_comparison_{timestamp}.png")


if __name__ == "__main__":
    cfg = load_config("config.yaml")
    inference_ldm_cnet(
        cfg,
        cnet_ckpt=cfg["paths"]["cnet_ldm_ckpt"],
        vqvae_path=cfg["paths"]["vqvae_ckpt"],
        n_samples=8
    )