import torch
import torch.nn as nn
import torch.nn.functional as F
from stable_diffusion.conditional.u_net_cond import UNetConditional
from ddpm.noise_scheduler import NoiseScheduler
from stable_diffusion.autoencoder.vae import VAE
from stable_diffusion.autoencoder.vqvae import VQVAE
from typing import Union


class LatentDiffusionConditional(nn.Module):
    def __init__(self, model:UNetConditional, autoencoder: Union[VAE, VQVAE], scheduler: NoiseScheduler, device:str = "cpu"):
        super().__init__()
        self.device = device
        self.scheduler =scheduler
        self.unet_cond = model
        self.autoencoder = autoencoder

    def compute_loss(self,x0: torch.Tensor, class_label: torch.Tensor | None = None, p_uncond: float = 0.1, image_cond: torch.Tensor | None = None):
        with torch.no_grad():
            z, _, _ = self.autoencoder.encode(x0)
        B = z.shape[0]
        t = torch.randint(0,len(self.scheduler.betas),(B,),device=self.device)
        noise = torch.randn_like(z)
        z_t = self.scheduler.q_sample(z, t, noise)

        context_mask = None
        if class_label is not None:
            # (B,) → 1 = on droppe le label (10%), 0 = on le garde 
            context_mask = torch.bernoulli(
                torch.full((B,), p_uncond, device=self.device)
            )
        if image_cond is not None:
            drop_mask = torch.bernoulli(
                torch.full((B,), p_uncond, device=self.device)
            ).view(B, 1, 1, 1)
            image_cond = image_cond * (1 - drop_mask)

        pred_noise = self.unet_cond(z_t, t, class_label, context_mask, image_cond)
        return F.mse_loss(pred_noise, noise)

    @torch.no_grad()
    def sample(self, n_samples, latent_shape, class_label = None,
            guidance_scale = 5.0, image_cond=None ):
        self.unet_cond.eval()
        z = torch.randn(n_samples, *latent_shape, device=self.device)
        T = len(self.scheduler.betas)

        # Double batch trick : [cond | uncond] en une seule passe
        if (class_label is not None or image_cond is not None) and guidance_scale != 1.0:
            use_cfg = True
        else:
            use_cfg = False

        if use_cfg:
            labels_doubled = class_label.repeat(2) if class_label is not None else None  # (2N,)
            context_mask = torch.zeros(2 * n_samples, device=self.device)
            context_mask[n_samples:] = 1. # 2ème moitié = uncond

            # Filtre : cond=filtre_réel | uncond=filtre_zéro
            if image_cond is not None:
                image_cond_doubled = torch.cat([
                    image_cond,
                    torch.zeros_like(image_cond)
                ], dim=0)  # (2N, 1, H, W)
            else:
                image_cond_doubled = None

        for t_val in reversed(range(T)):
            t = torch.full((n_samples,), t_val, device=self.device, dtype=torch.long)

            if use_cfg:
                # Une seule passe avec batch doublé
                eps = self.unet_cond(
                    z.repeat(2, 1, 1, 1), # (2N, C, H, W)
                    t.repeat(2), # (2N,)
                    class_label=labels_doubled,
                    context_mask=context_mask,
                    image_cond=image_cond_doubled
                )
                eps_cond = eps[:n_samples]# (N, C, H, W)
                eps_uncond = eps[n_samples:] # (N, C, H, W)
                # CFG formula : ε_uncond + w * (ε_cond - ε_uncond)
                pred_noise = eps_uncond + guidance_scale * (eps_cond - eps_uncond)
            else:
                # Pas de CFG : passe simple
                pred_noise = self.unet_cond(z, t, class_label=class_label, image_cond=image_cond)

            mean = self.scheduler.p_mean(z, t, pred_noise)
            if t_val > 0:
                std = self.scheduler.p_variance(t, z.shape)
                z = mean + std * torch.randn_like(z)
            else:
                z = mean

        # Décoder le latent image
        images = self.autoencoder.decode(z)
        return ((images.clamp(-1, 1) + 1) / 2).cpu()

