"""
On choisit d'implémenter train_vae avec "binary_cross_entropy_with_logits" L=−[y⋅log(σ(x))+(1−y)⋅log(1−σ(x))]. Le problème : la BCE laisse le discriminateur accumuler des logits de plus en plus grands → il devient trop fort → le générateur n'arrive plus à le tromper → mode collapse ou entraînement qui diverge.
"""

import torch
import torch.nn.functional as F

from stable_diffusion.autoencoder.vae import VAE
from stable_diffusion.autoencoder.discriminator import PatchGANDiscriminator
from stable_diffusion.autoencoder.lpips import load_lpips
from config_loader import load_config
from dataset import get_dataloader
from torch.optim import Adam
from tqdm import tqdm
from torch.amp import autocast, GradScaler

def kl_loss(mu, log_var):
    return 0.5 * torch.mean(mu**2 + log_var.exp() - log_var - 1)

def train_vae(cfg: dict, resume_from: str = None, save_path: str = "vae.pth"):
    torch.manual_seed(cfg["seed"])
    device = cfg["device"]
    print(f"Device : {device}")

    dataloader = get_dataloader(cfg["data"])

    vae = VAE(
        img_ch = cfg["vae"]["img_ch"],
        latent_ch = cfg["vae"]["latent_ch"],
        channels = cfg["vae"]["channels"],    
        has_attn = cfg["vae"]["has_attn"],    
        groups = cfg["vae"]["groups"],
        dim_time = cfg["vae"]["dim_time"],
        ).to(device)

    discriminator = PatchGANDiscriminator(img_ch=cfg["discriminator"]["img_ch"]).to(device)
    lpips = load_lpips(cfg["paths"]["lpips_lin"]).to(device)

    optimizer_vae = Adam(vae.parameters(), lr=cfg["train_vae"]["lr"], betas=(0.5, 0.999))
    optimizer_discriminator = Adam(discriminator.parameters(), lr=cfg["train_vae"]["lr"], betas=(0.5, 0.999))

    scaler_vae = GradScaler("cuda")
    scaler_discriminator = GradScaler("cuda")

    num_epochs = cfg["train_vae"]["epochs"]
    disc_start = cfg["train_vae"]["disc_start"]

    lambda_lpips = cfg["loss"]["lambda_lpips"]
    lambda_adv = cfg["loss"]["lambda_adv"]
    lambda_kl = cfg["loss"]["lambda_kl"]
    global_step = 0

    for epoch in range(num_epochs):
        vae.train()
        discriminator.train()
        total_loss_vae = []
        total_loss_discriminator = []

        for x0, _ in tqdm(dataloader, desc=f"Epoch {epoch+1}/{num_epochs}"):
            x0 = x0.to(device)
            
            #Update VAE
            with autocast(device_type="cuda", dtype=torch.float16):
                x_pred, mu, log_var = vae(x0)
                reconstitution_loss = F.l1_loss(x_pred, x0)
                perceptual_loss = lpips(x_pred, x0).mean()
                kl_loss_val = kl_loss(mu, log_var)
                adversarial_gen_loss = 0.0
                if global_step >= disc_start:
                    logits_fake = discriminator(x_pred)
                    adversarial_gen_loss = F.binary_cross_entropy_with_logits(logits_fake, torch.ones_like(logits_fake))
                loss_vae = reconstitution_loss + lambda_lpips * perceptual_loss + lambda_kl * kl_loss_val + lambda_adv * adversarial_gen_loss
                total_loss_vae.append(loss_vae.item())

            optimizer_vae.zero_grad()
            scaler_vae.scale(loss_vae).backward()
            scaler_vae.step(optimizer_vae)
            scaler_vae.update()
            
            #Update Discriminator
            if global_step >= disc_start:
                with autocast(device_type="cuda", dtype=torch.float16):
                    logits_real = discriminator(x0)
                    logits_fake_d = discriminator(x_pred.detach())
                    real_loss = F.binary_cross_entropy_with_logits(logits_real, torch.ones_like(logits_real))
                    fake_loss = F.binary_cross_entropy_with_logits(logits_fake_d, torch.zeros_like(logits_fake_d))
                    loss_discriminator = 0.5 * (real_loss + fake_loss)
                    total_loss_discriminator.append(loss_discriminator.item())

                optimizer_discriminator.zero_grad()
                scaler_discriminator.scale(loss_discriminator).backward()
                scaler_discriminator.step(optimizer_discriminator)
                scaler_discriminator.update()
            global_step += 1

        print(f"Epoch {epoch+1} | VAE loss: {sum(total_loss_vae)/len(total_loss_vae):.4f}")

    torch.save(vae.state_dict(), save_path)
    print(f"Poids model VAE sauvegardé: {save_path}")


if __name__ == "__main__":
    import os
    cfg = load_config("config.yaml")
    os.makedirs(cfg["paths"]["save_dir"], exist_ok=True)
    train_vae(cfg, save_path=cfg["paths"]["vae_ckpt"])