import torch
from torchvision.utils import save_image

from config_loader import load_config
from ddpm.u_net import UNet
from ddpm.noise_scheduler import NoiseScheduler
from ddpm.diffusion import DDPM


def inference(cfg: dict, weights_path: str, save_path: str = "ddpm_samples.png"):
    device = cfg["device"]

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

    model.load_state_dict(torch.load(weights_path, map_location=device))
    print(f"Poids chargés : {weights_path}")

    scheduler = NoiseScheduler(
        T=cfg["scheduler"]["T"],
        beta_start=cfg["scheduler"]["beta_start"],
        beta_end=cfg["scheduler"]["beta_end"],
        device=device,
    )

    ddpm = DDPM(model, scheduler, device)

    images = ddpm.sample(n_samples=16, img_shape=(cfg["unet"]["in_ch"], 32, 32))

    save_image(images, save_path, nrow=4)
    print(f"Images sauvegardées : {save_path}")


if __name__ == "__main__":
    import os
    cfg = load_config("config.yaml")
    os.makedirs("results", exist_ok=True)
    inference(cfg, weights_path=cfg["paths"]["ddpm_ckpt"], save_path="results/ddpm_samples.png")