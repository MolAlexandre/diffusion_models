import torch
import torch.nn as nn
from torch.amp import autocast, GradScaler
from torch.optim import AdamW
from tqdm import tqdm

from config_loader import load_config
from dataset import get_dataloader
from stable_diffusion.text.captions import mnist_captions
from stable_diffusion.text2img.text_to_image import build_text2img
from stable_diffusion.utils.ema import EMA
from stable_diffusion.utils.latent_scale import measure_latent_scale


def fit(networks: nn.Module, batch_loss, dataloader, cfg: dict, device: str, ema: EMA | None = None):
    """
    La boucle d'entraînement, commune à train_text2img, train_sdxl et train_lora.
    batch_loss(x0, label) rend la perte d'un batch, cfg est la section train_... du modèle.
    """
    params = [p for p in networks.parameters() if p.requires_grad]
    optimizer = AdamW(params, lr=cfg["lr"])

    # bfloat16 garde l'étendue de float32 : pas besoin de scaler. En float16, il évite que les petits gradients tombent à 0
    use_amp = device == "cuda"
    dtype = torch.bfloat16 if use_amp and torch.cuda.is_bf16_supported(including_emulation=False) else torch.float16
    scaler = GradScaler("cuda", enabled=use_amp and dtype == torch.float16)

    for epoch in range(cfg["epochs"]):
        networks.train()
        total_loss = []

        for step, (x0, label) in enumerate(tqdm(dataloader, desc=f"Epoch: {epoch+1}/{cfg['epochs']}")):
            x0 = x0.to(device, non_blocking=True)
            with autocast(device_type=device, dtype=dtype, enabled=use_amp):
                loss = batch_loss(x0, label)
            scaler.scale(loss / cfg["accum_steps"]).backward()
            total_loss.append(loss.item())

            if (step + 1) % cfg["accum_steps"] == 0:    # les gradients de accum_steps batches comptent comme un seul
                scaler.unscale_(optimizer)              # avant d'écrêter, on retire le facteur du scaler
                nn.utils.clip_grad_norm_(params, cfg["grad_clip"])
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                if ema is not None:
                    ema.update()

        print(f"Epoch {epoch+1} | loss: {sum(total_loss)/len(total_loss):.4f}")


def train_text2img(cfg: dict, vae_path: str, save_path: str = "text2img.pth"):
    torch.manual_seed(cfg["seed"])
    device = cfg["device"]
    print(f"Device : {device}")

    dataloader = get_dataloader(cfg["data"])
    pipe = build_text2img(cfg, vae_path)
    pipe.autoencoder.scale = measure_latent_scale(pipe.autoencoder, dataloader, device)

    networks = pipe.learned()   # le U-Net, et le text encoder s'il n'est pas gelé
    print(f"Paramètres entraînés : {sum(p.numel() for p in networks.parameters())/1e6:.1f} M")
    ema = EMA(networks, decay=cfg["train_text2img"]["ema_decay"])

    def batch_loss(x0, label):
        return pipe.compute_loss(x0, mnist_captions(label), cfg["train_text2img"]["p_uncond"])

    fit(networks, batch_loss, dataloader, cfg["train_text2img"], device, ema)

    pipe.save(save_path, ema.state_dict())
    print(f"Poids text2img sauvegardés : {save_path}")


if __name__ == "__main__":
    import os
    cfg = load_config("config.yaml")
    os.makedirs(cfg["paths"]["save_dir"], exist_ok=True)
    train_text2img(cfg, vae_path=cfg["paths"]["vae_ckpt"], save_path=cfg["paths"]["text2img_ckpt"])
