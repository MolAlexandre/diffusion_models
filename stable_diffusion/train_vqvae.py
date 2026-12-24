import torch
import torch.nn as nn
import torch.nn.functional as F

from stable_diffusion.autoencoder.vqvae import VQVAE
from stable_diffusion.autoencoder.discriminator import PatchGANDiscriminator
from stable_diffusion.autoencoder.lpips import load_lpips
from config_loader import load_config
from dataset import get_dataloader
from torch.optim import Adam
from torch.amp import autocast, GradScaler
from tqdm import tqdm


def hinge_discriminator_loss(logits_real: torch.Tensor, logits_fake: torch.Tensor):
    """
    PatchGANDiscriminator donne une grille de logits ]-inf, inf[. Hinge loss punit uniquement les cas pas assez confiants cad logits entre -1 et +1 car sinon le reLu les mets à zéro.
    Avec la BCE, le discriminateur continue d'optimiser indefiniment meme quand il est deja tres confiant, ce qui le rend trop dominant et destabilise le generateur.
    Ici, des que les logits depassent les marges ±1, le gradient est exactement zero :
    D s'arrete d'optimiser et laisse de la place au generateur pour apprendre.
    """
    loss_real = torch.mean(F.relu(1.0 - logits_real))
    loss_fake = torch.mean(F.relu(1.0 + logits_fake))
    return 0.5 * (loss_real + loss_fake)

def adaptive_weight(nll_loss: torch.Tensor, generator_loss: torch.Tensor, last_layer: torch.nn.Parameter):
    """
    Poids adaptatif lambda : equilibre dynamiquement rec_loss et g_loss.
    On mesure les normes des gradients des deux losses au meme point (last_layer) pour savoir laquelle domine et on reduit celle qui est trop forte.
    """
    nll_grads = torch.autograd.grad(nll_loss, last_layer, retain_graph=True)[0]
    generator_grads = torch.autograd.grad(generator_loss, last_layer, retain_graph=True)[0]
    lambda_generator_adapt = torch.norm(nll_grads) / (torch.norm(generator_grads) + 1e-4)
    return torch.clamp(lambda_generator_adapt, 0.0, 1e4).detach()


def train_vqvae(cfg: dict, resume_from: str = None, save_path: str = "vqvae.pth"):
    torch.manual_seed(cfg["seed"])
    device = cfg["device"]
    print(f"Device : {device}")

    dataloader = get_dataloader(cfg["data"])

    vqvae = VQVAE(
        img_ch=cfg["vqvae"]["img_ch"],
        latent_ch=cfg["vqvae"]["latent_ch"],
        channels=cfg["vqvae"]["channels"],
        has_attn=cfg["vqvae"]["has_attn"],
        groups=cfg["vqvae"]["groups"],
        codebook_size=cfg["vqvae"]["codebook_size"],
        embedding_dim=cfg["vqvae"]["embedding_dim"],
        beta=cfg["vqvae"]["beta"],
    ).to(device)
    discriminator = PatchGANDiscriminator(img_ch=cfg["discriminator"]["img_ch"]).to(device)
    lpips = load_lpips(cfg["paths"]["lpips_lin"]).to(device)  # s'entraîne pas

    optimizer_vqvae = Adam(vqvae.parameters(), lr=cfg["train_vqvae"]["lr"], betas=(0.5, 0.999))
    optimizer_discriminator = Adam(discriminator.parameters(), lr=cfg["train_vqvae"]["lr"], betas=(0.5, 0.999))

    scaler_vqvae = GradScaler("cuda")
    scaler_discriminator = GradScaler("cuda")

    global_step = 0
    num_epochs = cfg["train_vqvae"]["epochs"]
    disc_start = cfg["train_vqvae"]["disc_start"]

    lambda_lpips = cfg["loss"]["lambda_lpips"]
    lambda_pixel_rec = cfg["loss"]["lambda_pixel_rec"]
    lambda_codebook = cfg["loss"]["lambda_codebook"]

    for epoch in range(num_epochs):
        vqvae.train()
        discriminator.train()
        total_loss_vqvae = []
        total_loss_discriminator = []

        for x0, _ in tqdm(dataloader, desc=f"Epoch {epoch+1}/{num_epochs}"):
            x0 = x0.to(device)

            # VQVAE step
            with autocast(device_type="cuda", dtype=torch.float16):
                x_pred, vq_loss, _ = vqvae(x0)
                reconstruction_loss = F.l1_loss(x_pred, x0)
                perception_loss = lpips(x_pred, x0).mean()
                nll_loss = lambda_pixel_rec * reconstruction_loss + lambda_lpips * perception_loss

            generator_loss_weighted = torch.tensor(0.0, device=device)

            if global_step >= disc_start:
                # En pratique au lieu de saturing E[log(1-D(G(x)))] du BCE qui écrase le gradient au départ, on utilise non-saturing gan -E[log D(G(x))] or nous dans le cas du PatchGan pas de sigmoid dans le discriminateur donc entre ±inf donc -E[D(G(x))].
                with autocast(device_type="cuda", dtype=torch.float16):
                    logits_fake = discriminator(x_pred)
                    generator_loss = -torch.mean(logits_fake)
                last_layer = vqvae.get_last_layer()
                # adaptive_weight utilise autograd.grad → hors autocast (FP32 pour la stabilité)
                lambda_generator_adapt = adaptive_weight(nll_loss, generator_loss, last_layer)
                generator_loss_weighted = lambda_generator_adapt * generator_loss

            loss_vqvae = nll_loss + lambda_codebook * vq_loss + generator_loss_weighted
            total_loss_vqvae.append(loss_vqvae.item())

            optimizer_vqvae.zero_grad()
            scaler_vqvae.scale(loss_vqvae).backward()
            scaler_vqvae.step(optimizer_vqvae)
            scaler_vqvae.update()

            # Discriminator step
            if global_step >= disc_start:
                # Dans gan normal on veut maximiser D: log(D(x_reel)) + log(1-D(G(x_fake))) et minimiser G log(1-D(G(x_fake))) : on utilise pas BCE car logits dans sigmoid
                with autocast(device_type="cuda", dtype=torch.float16):
                    logits_real = discriminator(x0.detach())
                    logits_fake = discriminator(x_pred.detach())  # ne remonte pas dans le VQVAE
                    loss_discriminator = hinge_discriminator_loss(logits_real, logits_fake)
                total_loss_discriminator.append(loss_discriminator.item())

                optimizer_discriminator.zero_grad()
                scaler_discriminator.scale(loss_discriminator).backward()
                scaler_discriminator.step(optimizer_discriminator)
                scaler_discriminator.update()

            global_step += 1

        print(f"Epoch {epoch+1} | VQAE loss: {sum(total_loss_vqvae)/len(total_loss_vqvae):.4f}")

    torch.save(vqvae.state_dict(), save_path)
    print(f"Poids model VQAE sauvegardé: {save_path}")


if __name__ == "__main__":
    import os
    cfg = load_config("config.yaml")
    os.makedirs(cfg["paths"]["save_dir"], exist_ok=True)
    train_vqvae(cfg, save_path=cfg["paths"]["vqvae_ckpt"])