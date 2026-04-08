import torch
from torch.optim import Adam
from tqdm import tqdm
from config_loader import load_config
from dataset import get_dataloader
from ddpm.noise_scheduler import NoiseScheduler
from ddpm.u_net import UNet
from controlNet.controlnet import ControlNet
from controlNet.diffusion import DDPMControlNet
from stable_diffusion.utils.filters import canny_filter
import os


def train_ddpm_cnet(cfg: dict, unet_ckpt: str, save_path: str = "cnet_ddpm.pth"):
    device = cfg["device"]
    torch.manual_seed(cfg["seed"])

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

    cnet = ControlNet(
        cnet_in_ch=1,
        unet=unet,
        model_ckpt=unet_ckpt,
        device=device,
        down_sample_factor=1
    ).to(device)

    ddpm_cnet = DDPMControlNet(model=cnet, scheduler=scheduler, device=device)
    optimizer = Adam(cnet.get_params(), lr=cfg["train"]["lr"])
    dataloader = get_dataloader(cfg["data"])

    for epoch in range(cfg["train"]["epochs"]):
        cnet.train()
        total_loss = []

        for x0, _ in tqdm(dataloader, desc=f"Epoch {epoch+1}/{cfg['train']['epochs']}"):
            x0 = x0.to(device)

            with torch.no_grad():
                hint = canny_filter(x0)

            optimizer.zero_grad()
            loss = ddpm_cnet.compute_loss(x0, hint)
            loss.backward()
            optimizer.step()
            total_loss.append(loss.item())

        print(f"Epoch {epoch+1} | loss: {sum(total_loss)/len(total_loss):.4f}")

    torch.save(cnet.state_dict(), save_path)
    print(f"ControlNet DDPM sauvegardé : {save_path}")


if __name__ == "__main__":
    cfg = load_config("config.yaml")
    os.makedirs(cfg["paths"]["save_dir"], exist_ok=True)
    train_ddpm_cnet(cfg, unet_ckpt=cfg["paths"]["ddpm_ckpt"], save_path=cfg["paths"]["cnet_ddpm_ckpt"])