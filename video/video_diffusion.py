import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms.functional as TF
import torchvision.utils as vutils
from ddim.noise_scheduler import DDIMScheduler
from ddpm.noise_scheduler import NoiseScheduler
from stable_diffusion.utils.latent_scale import ScaledAutoencoder


class VideoDiffusion(nn.Module):
    """La latent diffusion des images, avec un axe de plus : (B, F, C, H, W). Le modèle prédit le bruit ε."""
    def __init__(self, model: nn.Module, autoencoder: ScaledAutoencoder, scheduler: NoiseScheduler, device: str = "cpu"):
        super().__init__()
        self.model = model
        self.autoencoder = autoencoder
        self.scheduler = scheduler
        self.device = device

    @torch.no_grad()
    def encode(self, video: torch.Tensor):
        z, _, _ = self.autoencoder.encode(video.flatten(0, 1))  # le VAE ne connaît que des images : (B·F, C, H, W)
        return z.unflatten(0, video.shape[:2])

    @torch.no_grad()
    def decode(self, z: torch.Tensor):
        video = self.autoencoder.decode(z.flatten(0, 1))
        return ((video.clamp(-1, 1) + 1) / 2).unflatten(0, z.shape[:2]).cpu()  # dans [0, 1]

    def compute_loss(self, video: torch.Tensor, labels: torch.Tensor | None = None, p_uncond: float = 0.1,
                     num_images: int = 0):
        z = self.encode(video)
        B = z.shape[0]
        t = torch.randint(0, len(self.scheduler.betas), (B,), device=self.device)  # un seul t par vidéo
        noise = torch.randn_like(z)
        z_t = self.scheduler.q_sample(z, t, noise)

        cond = {}
        if labels is not None:
            cond = {"labels": labels, "context_mask": torch.bernoulli(torch.full((B,), p_uncond, device=self.device))}
        if num_images > 0:
            cond["num_images"] = num_images
        return F.mse_loss(self.model(z_t, t, **cond), noise)

    @torch.no_grad()
    def sample(self, n_samples: int, latent_shape: tuple, num_steps: int = 50, eta: float = 0.0,
               labels: torch.Tensor | None = None, guidance_scale: float = 1.0):
        """DDIM. latent_shape = (F, C, H, W), labels = (n_samples, num_digits)."""
        self.model.eval()
        z = torch.randn(n_samples, *latent_shape, device=self.device)

        cond = {}
        use_cfg = labels is not None and guidance_scale != 1.0
        if labels is not None:
            cond["labels"] = labels.unsqueeze(1).expand(-1, latent_shape[0], -1)  # la même condition à chaque instant
        if use_cfg:
            cond["labels"] = cond["labels"].repeat(2, 1, 1)
            cond["context_mask"] = torch.zeros(2 * n_samples, device=self.device)
            cond["context_mask"][n_samples:] = 1.  # 2ème moitié = uncond

        scheduler = DDIMScheduler(
            T=len(self.scheduler.betas),
            beta_start=self.scheduler.betas[0].item(),
            beta_end=self.scheduler.betas[-1].item(),
            device=self.device
        )
        timesteps = scheduler.set_timesteps(num_steps)
        for t_val, t_prev_val in zip(timesteps, timesteps[1:] + [0]):
            t = torch.full((n_samples,), t_val, device=self.device, dtype=torch.long)
            t_prev = torch.full((n_samples,), t_prev_val, device=self.device, dtype=torch.long)
            if use_cfg:
                eps_cond, eps_uncond = self.model(z.repeat(2, 1, 1, 1, 1), t.repeat(2), **cond).chunk(2)
                pred_noise = eps_uncond + guidance_scale * (eps_cond - eps_uncond)
            else:
                pred_noise = self.model(z, t, **cond)
            z = scheduler.ddim_step(t, t_prev, z, pred_noise, eta, clip=False)

        return self.decode(z)  # (n_samples, F, C, H, W)


def save_videos(videos: torch.Tensor, path: str, fps: int = 8):
    """videos : (n, F, C, H, W) dans [0, 1]. Une planche path.png, une ligne par vidéo, et un path.gif."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    n, num_frames = videos.shape[:2]
    vutils.save_image(videos.flatten(0, 1), f"{path}.png", nrow=num_frames)

    frames = [
        TF.to_pil_image(vutils.make_grid(videos[:, f], nrow=max(1, round(n ** 0.5))))
        for f in range(num_frames)
    ]
    frames[0].save(f"{path}.gif", save_all=True, append_images=frames[1:], duration=1000 // fps, loop=0)
    print(f"Vidéos sauvegardées : {path}.png et {path}.gif")
