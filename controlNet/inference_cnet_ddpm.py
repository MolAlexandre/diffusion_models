import torch
import torchvision.utils as vutils
from ddpm.u_net import UNet
from ddpm.noise_scheduler import NoiseScheduler
from controlNet.controlnet import ControlNet
from controlNet.diffusion import DDPMControlNet
from stable_diffusion.utils.filters import canny_filter
from config import DDPM_MNIST
from dataset import get_dataloader
import os
from datetime import datetime


def inference_ddpm_cnet(cnet_ckpt: str, n_samples: int = 8):
    cfg = DDPM_MNIST
    device = cfg.device

    # 1. Construire le UNet + ControlNet
    unet = UNet(
        in_ch=cfg.unet.in_ch,
        out_ch=cfg.unet.out_ch,
        channels=cfg.unet.channels,
        has_attn=cfg.unet.has_attn,
        dim_time=cfg.unet.dim_time,
        groups=cfg.unet.groups,
    ).to(device)

    scheduler = NoiseScheduler(
        T=cfg.scheduler.T,
        beta_start=cfg.scheduler.beta_start,
        beta_end=cfg.scheduler.beta_end,
        device=device
    )

    cnet = ControlNet(
        cnet_in_ch=1,
        unet=unet,
        model_ckpt=None,      # on charge manuellement ci-dessous
        device=device,
        down_sample_factor=1
    ).to(device)

    cnet.load_state_dict(torch.load(cnet_ckpt, map_location=device))
    cnet.eval()

    ddpm_cnet = DDPMControlNet(model=cnet, scheduler=scheduler, device=device)

    # Récupérer des vraies images MNIST pour extraire les hints
    cfg.data.num_workers = 0
    dataloader = get_dataloader(cfg.data)
    x0, labels = next(iter(dataloader))
    x0 = x0[:n_samples].to(device)

    with torch.no_grad():
        hint = canny_filter(x0)   # [n_samples, 1, H, W]

    # Générer les images conditionnées par le hint
    img_shape = (cfg.unet.in_ch, cfg.data.img_size, cfg.data.img_size)
    generated = ddpm_cnet.sample(
        n_samples=n_samples,
        img_shape=img_shape,
        hint=hint
    )   # [n_samples, 1, H, W] dans [0, 1]

    os.makedirs("results", exist_ok=True)
    timestamp = datetime.now().strftime("%m%d_%H%M")

    x0_orinal = (x0.cpu() + 1) / 2
    hint_disp = (hint.cpu() + 1) / 2

    combined = torch.cat([x0_orinal, hint_disp, generated], dim=0)
    vutils.save_image(combined, f"results/cnet_comparison_{timestamp}.png", nrow=n_samples)

    print(f"Résultats sauvegardés dans results/cnet_comparison_{timestamp}.png")

if __name__ == "__main__":
    inference_ddpm_cnet(
        cnet_ckpt="save_model/cnet_ddpm.pth",
        n_samples=8
    )