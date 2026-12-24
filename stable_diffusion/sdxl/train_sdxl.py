import torch

from config_loader import load_config
from dataset import get_dataloader
from stable_diffusion.sdxl.micro_conditioning import random_size_and_crop
from stable_diffusion.sdxl.sdxl import build_sdxl
from stable_diffusion.text.captions import mnist_captions
from stable_diffusion.text2img.train_text2img import fit
from stable_diffusion.utils.ema import EMA
from stable_diffusion.utils.latent_scale import measure_latent_scale


def train_sdxl(cfg: dict, vae_path: str, save_path: str = "sdxl.pth"):
    torch.manual_seed(cfg["seed"])
    device = cfg["device"]
    print(f"Device : {device}")

    dataloader = get_dataloader(cfg["data"])
    pipe = build_sdxl(cfg, vae_path)
    pipe.autoencoder.scale = measure_latent_scale(pipe.autoencoder, dataloader, device)

    networks = pipe.learned()   # le U-Net, et les text encoders qui ne sont pas gelés
    print(f"Paramètres entraînés : {sum(p.numel() for p in networks.parameters())/1e6:.1f} M")
    ema = EMA(networks, decay=cfg["train_sdxl"]["ema_decay"])

    def batch_loss(x0, label):
        x0, micro = random_size_and_crop(x0)    # l'image et les six nombres qui disent ce qu'elle a subi
        return pipe.compute_loss(x0, mnist_captions(label), cfg["train_sdxl"]["p_uncond"], micro=micro)

    fit(networks, batch_loss, dataloader, cfg["train_sdxl"], device, ema)

    pipe.save(save_path, ema.state_dict())
    print(f"Poids SDXL sauvegardés : {save_path}")


if __name__ == "__main__":
    import os
    cfg = load_config("config.yaml")
    os.makedirs(cfg["paths"]["save_dir"], exist_ok=True)
    train_sdxl(cfg, vae_path=cfg["paths"]["vae_ckpt"], save_path=cfg["paths"]["sdxl_ckpt"])
