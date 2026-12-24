import torch
import torchvision.utils as vutils
from datetime import datetime

from config_loader import load_config
from rectified_flow.build import build_model, data_shape
from rectified_flow.flow import RectifiedFlow
from stable_diffusion.autoencoder.vae import load_vae
from stable_diffusion.utils.latent_scale import ScaledAutoencoder


def inference_rf(cfg: dict, vae_path: str, rf_path: str, classes: list = list(range(10)), n_per_class: int = 4):
    device = cfg["device"]
    rf_cfg = cfg["rectified_flow"]

    ckpt = torch.load(rf_path, map_location=device)
    model = build_model(cfg).to(device)
    model.load_state_dict(ckpt["weights"])
    print(f"Poids chargés : {rf_path}")

    vae = None
    if rf_cfg["space"] == "latent":
        vae = ScaledAutoencoder(load_vae(cfg, vae_path), ckpt["latent_scale"])
    flow = RectifiedFlow(model, vae, shift=rf_cfg["shift"], device=device)

    class_label = torch.tensor(classes, device=device).repeat_interleave(n_per_class)  # (N,)
    N = len(class_label)
    images = flow.sample(
        n_samples=N,
        shape=data_shape(cfg),
        num_steps=rf_cfg["num_steps"],
        guidance_scale=rf_cfg["guidance_scale"],
        cond={"class_label": class_label, "context_mask": torch.zeros(N, device=device)},
        uncond={"class_label": class_label, "context_mask": torch.ones(N, device=device)},
    )
    if vae is None:  # en pixels, le modèle rend directement une image dans [-1, 1]
        images = ((images.clamp(-1, 1) + 1) / 2).cpu()

    timestamp = datetime.now().strftime("%m%d_%H%M")
    save_path = f"results/rf_{rf_cfg['model']}_{rf_cfg['space']}_{timestamp}.png"
    vutils.save_image(images, save_path, nrow=n_per_class)  # une ligne par classe
    print(f"Images sauvegardées : {save_path}")


if __name__ == "__main__":
    import os
    cfg = load_config("config.yaml")
    os.makedirs("results", exist_ok=True)
    inference_rf(cfg, vae_path=cfg["paths"]["vae_ckpt"], rf_path=cfg["paths"]["rf_ckpt"])
