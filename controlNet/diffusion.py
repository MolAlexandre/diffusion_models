import torch
import torch.nn as nn
import torch.nn.functional as F
from controlNet.controlnet import ControlNet
from ddpm.noise_scheduler import NoiseScheduler
from controlNet.controlnet import ControlNet
from stable_diffusion.autoencoder.vqvae import VQVAE
from typing import Union
from stable_diffusion.autoencoder.vae import VAE

class DDPMControlNet(nn.Module):
    def __init__(self, model: ControlNet, scheduler: NoiseScheduler, device: str = "cpu"):
        super().__init__()
        self.model = model
        self.scheduler = scheduler
        self.device = device

    def compute_loss(self, x0: torch.Tensor, hint: torch.Tensor):
        B = x0.shape[0]
        t = torch.randint(0, len(self.scheduler.betas), (B,), device=self.device)
        noise = torch.randn_like(x0)
        x_t = self.scheduler.q_sample(x0, t, noise)
        pred_noise = self.model(x_t, t, hint)
        return F.mse_loss(pred_noise, noise)

    @torch.no_grad()
    def sample(self, n_samples: int, img_shape: tuple, hint: torch.Tensor):
        self.model.eval()
        x = torch.randn(n_samples, *img_shape, device=self.device)
        T = len(self.scheduler.betas)

        for t_val in reversed(range(T)):
            t = torch.full((n_samples,), t_val, device=self.device, dtype=torch.long)
            pred_noise = self.model(x, t, hint)
            mean = self.scheduler.p_mean(x, t, pred_noise)
            if t_val > 0:
                std = self.scheduler.p_variance(t, x.shape)
                x = mean + std * torch.randn_like(x)
            else:
                x = mean

        return ((x.clamp(-1, 1) + 1) / 2).cpu()

class LDMControlNet(nn.Module):
    def __init__(self, model: ControlNet, autoencoder: Union[VAE, VQVAE],
                 scheduler: NoiseScheduler, device: str = "cpu"):
        super().__init__()
        self.model = model
        self.autoencoder = autoencoder
        self.scheduler = scheduler
        self.device = device

    def compute_loss(self, x0: torch.Tensor, hint: torch.Tensor):
        with torch.no_grad():
            z, _, _ = self.autoencoder.encode(x0)   # pixel → latent
        B = z.shape[0]
        t = torch.randint(0, len(self.scheduler.betas), (B,), device=self.device)
        noise = torch.randn_like(z)
        z_t = self.scheduler.q_sample(z, t, noise)
        pred_noise = self.model(z_t, t, hint)        # hint reste en pixel space
        return F.mse_loss(pred_noise, noise)

    @torch.no_grad()
    def sample(self, n_samples: int, latent_shape: tuple, hint: torch.Tensor):
        self.model.eval()
        z = torch.randn(n_samples, *latent_shape, device=self.device)
        T = len(self.scheduler.betas)

        for t_val in reversed(range(T)):
            t = torch.full((n_samples,), t_val, device=self.device, dtype=torch.long)
            pred_noise = self.model(z, t, hint)
            mean = self.scheduler.p_mean(z, t, pred_noise)
            if t_val > 0:
                std = self.scheduler.p_variance(t, z.shape)
                z = mean + std * torch.randn_like(z)
            else:
                z = mean

        images = self.autoencoder.decode(z)          # latent → pixel
        return ((images.clamp(-1, 1) + 1) / 2).cpu()