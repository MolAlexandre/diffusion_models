import torch
import torch.nn as nn
import torch.nn.functional as F

from stable_diffusion.autoencoder.vae import VAE
from stable_diffusion.autoencoder.discriminator import PatchGANDiscriminator
from stable_diffusion.autoencoder.lpips import LPIPS
from config import Config
from dataset import get_dataloader
from torch.optim import Adam
import tqdm

def kl_loss(mu, log_var):
    return 0.5 * torch.mean(mu**2 + log_var.exp() - log_var - 1)

def train_vae(cfg: Config, resume_from: str = None, save_path:str = "vae_pth"):
    torch.manual_seed(cfg.seed)
    device = cfg.device
    print(f"Device : {device}")

    dataloader = get_dataloader(cfg.data)

    vae = VAE().to(device)
    discriminator = PatchGANDiscriminator(img_ch= cfg.discriminator.img_ch).to(device)
    lpips = LPIPS().eval().to(device)# s'entraîne pas

    optimizer_vae = Adam(vae.parameters(), lr=cfg.train.lr, betas=(0.5, 0.999))
    optimizer_discriminator = Adam(discriminator.parameters(), lr=cfg.train.lr, betas=(0.5, 0.999))

    num_epochs = cfg.train.epochs
    disc_start = cfg.train.disc_start

    lambda_lpips = cfg.loss.lambda_lpips
    lambda_adv = cfg.loss.lambda_adv
    lambda_kl = cfg.loss.lambda_kl
    global_step = 0

    for epoch in range(num_epochs):
        vae.train()
        total_loss_vae = []
        total_loss_discriminator = []
        
        for x0, _ in tqdm(dataloader, desc=f"Epoch {epoch+1}/{num_epochs}"):
            x0 = x0.to(device)
            # Update VAE
            x_pred, mu, log_var = vae(x0)
            reconstitution_loss = F.mse_loss(x_pred, x0)
            perceptual_loss = lpips(x_pred, x0)
            kl_loss_val = kl_loss(mu, log_var)
            adversial_gen = 0.0
            if global_step >= disc_start:
                adversial_gen = F.binary_cross_entropy_with_logits(discriminator(x_pred), torch.ones_like(discriminator(x_pred)))
            loss_vae = reconstitution_loss + lambda_lpips * perceptual_loss + lambda_kl * kl_loss_val + lambda_adv * adversial_gen
            total_loss_vae.append(loss_vae.item())
            total_loss_discriminator.append(loss_discriminator.item())
            
            optimizer_vae.zero_grad()
            loss_vae.backward()
            optimizer_vae.step()

            # Update Discriminator
            if global_step >= disc_start:
                real_loss = F.binary_cross_entropy_with_logits(
                                discriminator(x0),torch.ones_like(discriminator(x0)))
                fake_loss = F.binary_cross_entropy_with_logits(
                                discriminator(x_pred.detach()), torch.zeros_like(discriminator(x_pred.detach())))
                loss_discriminator = 0.5 * (real_loss + fake_loss)
                total_loss_discriminator.append[loss_discriminator]

                optimizer_discriminator.zero_grad()
                loss_discriminator.backward()
                optimizer_discriminator.step()
            global_step += 1
        
        print(f"Epoch {epoch+1} | VAE loss: {sum(total_loss_vae)/len(total_loss_vae):.4f}")

        

    torch.save(vae.state_dict(), save_path)
    print(f"Poids model VAE sauvegardé: {save_path}")


if __name__ == "__main__":
    train_vae()


