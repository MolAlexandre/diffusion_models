import torch
from torch.amp import autocast, GradScaler
from torch.optim import AdamW
from tqdm import tqdm

from config_loader import load_config
from dataset import get_dataloader
from rectified_flow.build import build_model
from rectified_flow.flow import RectifiedFlow
from stable_diffusion.autoencoder.vae import load_vae
from stable_diffusion.utils.ema import EMA
from stable_diffusion.utils.latent_scale import ScaledAutoencoder, measure_latent_scale


def train_rf(cfg: dict, vae_path: str, save_path: str = "rf.pth"):
    torch.manual_seed(cfg["seed"])
    device = cfg["device"]
    rf_cfg = cfg["rectified_flow"]
    print(f"Device : {device} | {rf_cfg['model']} | {rf_cfg['space']}")

    dataloader = get_dataloader({**cfg["data"], "batch_size": rf_cfg["batch_size"]})

    vae, latent_scale = None, 1.0
    if rf_cfg["space"] == "latent":
        vae = load_vae(cfg, vae_path)
        latent_scale = measure_latent_scale(vae, dataloader, device)
        vae = ScaledAutoencoder(vae, latent_scale)

    model = build_model(cfg).to(device)
    ema = EMA(model, decay=rf_cfg["ema_decay"])
    flow = RectifiedFlow(model, vae, shift=rf_cfg["shift"], device=device)
    optimizer = AdamW(model.parameters(), lr=rf_cfg["lr"], weight_decay=0.0)

    # Précision mixte sur GPU : bfloat16 si la carte le calcule vraiment, sinon float16 avec GradScaler
    use_amp = device == "cuda"
    dtype = torch.bfloat16 if use_amp and torch.cuda.is_bf16_supported(including_emulation=False) else torch.float16
    scaler = GradScaler("cuda", enabled=use_amp and dtype == torch.float16)

    for epoch in range(rf_cfg["epochs"]):
        model.train()
        total_loss = []

        for x0, class_label in tqdm(dataloader, desc=f"Epoch: {epoch+1}/{rf_cfg['epochs']}"):
            x0 = x0.to(device, non_blocking=True)
            class_label = class_label.to(device, non_blocking=True)
            # 1 = on droppe le label, pour le CFG
            context_mask = torch.bernoulli(torch.full((x0.shape[0],), rf_cfg["p_uncond"], device=device))

            optimizer.zero_grad(set_to_none=True)
            with autocast(device_type=device, dtype=dtype, enabled=use_amp):
                loss = flow.compute_loss(x0, class_label=class_label, context_mask=context_mask)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)  # gradients à leur vraie échelle avant l'écrêtage
            torch.nn.utils.clip_grad_norm_(model.parameters(), rf_cfg["grad_clip"])
            scaler.step(optimizer)
            scaler.update()
            ema.update()
            total_loss.append(loss.item())

        print(f"Epoch {epoch+1} | RF loss: {sum(total_loss)/len(total_loss):.4f}")

    # L'échelle du latent voyage avec les poids : la génération en a besoin
    torch.save({"weights": ema.state_dict(), "latent_scale": latent_scale}, save_path)
    print(f"Poids rectified flow (EMA) sauvegardés : {save_path}")


if __name__ == "__main__":
    import os
    cfg = load_config("config.yaml")
    os.makedirs(cfg["paths"]["save_dir"], exist_ok=True)
    train_rf(cfg, vae_path=cfg["paths"]["vae_ckpt"], save_path=cfg["paths"]["rf_ckpt"])
