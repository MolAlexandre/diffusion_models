import torch
import torch.nn as nn
import torch.nn.functional as F
from ddpm.u_net import UNet
from ddpm.noise_scheduler import NoiseScheduler
from ddim.noise_scheduler import DDIMScheduler
from stable_diffusion.autoencoder.vae import VAE
from stable_diffusion.autoencoder.vqvae import VQVAE
from typing import Union


class LatentDiffusion(nn.Module):
    def __init__(self, model, autoencoder: Union[VAE, VQVAE], scheduler: NoiseScheduler, device:str = "cpu"):
        super().__init__()
        self.device = device
        self.scheduler =scheduler
        self.model = model
        self.autoencoder = autoencoder

    def compute_loss(self,x0: torch.Tensor):
        with torch.no_grad():
            z, _, _ = self.autoencoder.encode(x0)
        B = z.shape[0]
        t = torch.randint(0,len(self.scheduler.betas),(B,),device=self.device)
        noise = torch.randn_like(z)
        z_t = self.scheduler.q_sample(z, t, noise)
        pred_noise = self.model(z_t, t)
        return F.mse_loss(pred_noise, noise)

    @torch.no_grad()
    def sample(self, n_samples, latent_shape):
        self.model.eval()
        z = torch.randn(n_samples, *latent_shape, device=self.device)  # ex: (N, 4, 32, 32)
        T = len(self.scheduler.betas)

        for t_val in reversed(range(T)):
            t = torch.full((n_samples,), t_val, device=self.device, dtype=torch.long)
            pred_noise = self.model(z, t)
            mean = self.scheduler.p_mean(z, t, pred_noise)
            if t_val > 0:
                std = self.scheduler.p_variance(t, z.shape)
                z = mean + std * torch.randn_like(z)
            else:
                z = mean

        # Décoder le latent image
        images = self.autoencoder.decode(z)
        return ((images.clamp(-1, 1) + 1) / 2).cpu()

    @torch.no_grad()
    def sample_ddim(self, n_samples, latent_shape, num_steps=100, eta=0.0):

        self.model.eval()
        z = torch.randn(n_samples, *latent_shape, device=self.device)

        ddim_scheduler = DDIMScheduler(
            T=len(self.scheduler.betas),
            beta_start=self.scheduler.betas[0].item(),
            beta_end=self.scheduler.betas[-1].item(),
            device=self.device
        )
        timesteps = ddim_scheduler.set_timesteps(num_steps)

        for i in range(len(timesteps)):
            t = torch.full((n_samples,), timesteps[i], device=self.device, dtype=torch.long)
            t_prev = torch.full((n_samples,), timesteps[i+1] if i+1 < len(timesteps) else 0, device=self.device, dtype=torch.long)
            pred_noise = self.model(z, t)
            z = ddim_scheduler.ddim_step(t, t_prev, z, pred_noise, eta)

        images = self.autoencoder.decode(z)
        return ((images.clamp(-1, 1) + 1) / 2).cpu()
