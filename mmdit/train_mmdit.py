import os
import torch
import torch.nn as nn
from torch.optim import Adam
from torch.amp import autocast, GradScaler
from tqdm import tqdm
from config_loader import load_config
from dataset import get_dataloader
from mmdit.mmdit import MMDiT
from rectified_flow.flow import RectifiedFlow
from stable_diffusion.autoencoder.vae import load_vae
from stable_diffusion.text.captions import mnist_captions
from stable_diffusion.text.clip_text import build_text_encoder
from stable_diffusion.text.tokenizer import build_tokenizer
from stable_diffusion.utils.ema import EMA
from stable_diffusion.utils.latent_scale import ScaledAutoencoder, measure_latent_scale


def train_mmdit(cfg: dict, vae_path: str, save_path: str = "mmdit.pth"):
    torch.manual_seed(cfg["seed"])
    device = cfg["device"]
    train = cfg["train_mmdit"]
    print(f"Device : {device}")

    dataloader = get_dataloader({**cfg["data"], "batch_size": train["batch_size"]})

    vae = load_vae(cfg, vae_path)
    latent_scale = measure_latent_scale(vae, dataloader, device)
    vae = ScaledAutoencoder(vae, latent_scale)

    tokenizer = build_tokenizer(cfg["text_encoder"])
    text_encoder = build_text_encoder(cfg["text_encoder"], tokenizer).to(device)
    mmdit = MMDiT(**cfg["mmdit"], dim_context=text_encoder.dim, dim_pooled=text_encoder.dim_pooled).to(device)
    flow = RectifiedFlow(mmdit, vae, shift=train["shift"], device=device)

    # Un text encoder avec des poids publiés reste gelé, sinon il apprend avec le MM-DiT
    models = nn.ModuleDict({"mmdit": mmdit})
    if not cfg["text_encoder"]["freeze"]:
        models["text_encoder"] = text_encoder
    params = list(models.parameters())
    print(f"Paramètres entraînés : {sum(p.numel() for p in params) / 1e6:.1f} M")

    optimizer = Adam(params, lr=train["lr"])
    ema = EMA(models, decay=train["ema_decay"])

    use_amp = device == "cuda"
    dtype = torch.bfloat16 if use_amp and torch.cuda.is_bf16_supported(including_emulation=False) else torch.float16
    scaler = GradScaler("cuda", enabled=use_amp and dtype == torch.float16)  # inutile en bfloat16

    for epoch in range(train["epochs"]):
        models.train()
        total_loss = []

        for step, (x0, labels) in enumerate(tqdm(dataloader, desc=f"Epoch: {epoch+1}/{train['epochs']}")):
            x0 = x0.to(device, non_blocking=True)
            # CFG : une légende sur dix est remplacée par la phrase vide
            drop = torch.rand(len(labels)) < train["p_uncond"]
            captions = ["" if d else c for c, d in zip(mnist_captions(labels), drop)]
            ids = tokenizer(captions).to(device, non_blocking=True)  # (B, L)

            with autocast(device_type=device, dtype=dtype, enabled=use_amp):
                context, pooled = text_encoder(ids)  # (B, L, D) et (B, D)
                loss = flow.compute_loss(x0, context=context, pooled=pooled)
            scaler.scale(loss / train["accum_steps"]).backward()
            total_loss.append(loss.item())

            if (step + 1) % train["accum_steps"] == 0:
                scaler.unscale_(optimizer)  # les vrais gradients, avant de les écrêter
                nn.utils.clip_grad_norm_(params, train["grad_clip"])
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                ema.update()

        print(f"Epoch {epoch+1} | MM-DiT loss: {sum(total_loss)/len(total_loss):.4f}")

    ema.copy_to(models)
    weights = {name: model.state_dict() for name, model in models.items()}
    torch.save({**weights, "latent_scale": latent_scale}, save_path)
    print(f"Poids MM-DiT sauvegardés : {save_path}")


if __name__ == "__main__":
    cfg = load_config("config.yaml")
    os.makedirs(cfg["paths"]["save_dir"], exist_ok=True)
    train_mmdit(cfg, vae_path=cfg["paths"]["vae_ckpt"], save_path=cfg["paths"]["mmdit_ckpt"])
