import torch
import torch.nn as nn
import torch.nn.functional as F


def shift_time(t: torch.Tensor, shift: float) -> torch.Tensor:
    """t' = k t / (1 + (k - 1) t) : avec k > 1, on passe plus de temps à fort bruit (SD3, grandes images)."""
    return shift * t / (1 + (shift - 1) * t)


class RectifiedFlow(nn.Module):
    """
    t ∈ [0, 1], de l'image (t = 0) au bruit (t = 1), en ligne droite :
        x_t = (1 - t) x0 + t ε        v = dx_t/dt = ε - x0
    Le modèle prédit la vitesse v. Il reçoit 1000 t, l'échelle attendue par le time embedding.
    """
    def __init__(self, model: nn.Module, autoencoder: nn.Module | None = None, shift: float = 1.0,
                 device: str = "cpu"):
        super().__init__()
        self.model = model
        self.autoencoder = autoencoder  # None → on travaille directement sur x0 (pixels, ou latent déjà calculé)
        self.shift = shift
        self.device = device

    def sample_t(self, B: int) -> torch.Tensor:
        """Tirage logit-normal : t = sigmoid(u), u ~ N(0, 1). Le milieu du trajet, le plus dur, sort plus souvent."""
        t = torch.sigmoid(torch.randn(B, device=self.device))
        return shift_time(t, self.shift)  # (B,)

    def compute_loss(self, x0: torch.Tensor, **cond) -> torch.Tensor:
        if self.autoencoder is not None:
            with torch.no_grad():
                x0, _, _ = self.autoencoder.encode(x0)

        B = x0.shape[0]
        t = self.sample_t(B)
        noise = torch.randn_like(x0)
        t_ = t.view(B, *([1] * (x0.dim() - 1)))  # (B, 1, 1, 1), ou (B, 1, 1, 1, 1) pour une vidéo
        x_t = (1 - t_) * x0 + t_ * noise

        pred_v = self.model(x_t, 1000 * t, **cond)
        return F.mse_loss(pred_v, noise - x0)

    def velocity(self, x: torch.Tensor, t: torch.Tensor, guidance_scale: float, cond: dict, uncond: dict | None):
        if uncond is None or guidance_scale == 1.0:
            return self.model(x, 1000 * t, **cond)

        # Une seule passe avec batch doublé : [cond | uncond]
        both = {k: torch.cat([cond[k], uncond[k]]) for k in cond}
        v = self.model(x.repeat(2, *([1] * (x.dim() - 1))), 1000 * t.repeat(2), **both)
        v_cond, v_uncond = v.chunk(2)
        return v_uncond + guidance_scale * (v_cond - v_uncond)

    @torch.no_grad()
    def sample(self, n_samples: int, shape: tuple, num_steps: int = 28, guidance_scale: float = 1.0,
               cond: dict | None = None, uncond: dict | None = None) -> torch.Tensor:
        """Euler de t = 1 à t = 0. Avec un autoencodeur : images dans [0, 1]. Sans : x0 tel quel."""
        self.model.eval()
        x = torch.randn(n_samples, *shape, device=self.device)
        times = shift_time(torch.linspace(1, 0, num_steps + 1, device=self.device), self.shift)

        for t, t_next in zip(times[:-1], times[1:]):
            v = self.velocity(x, t.expand(n_samples), guidance_scale, cond or {}, uncond)
            x = x + (t_next - t) * v  # t_next < t : on remonte la vitesse, du bruit vers l'image

        if self.autoencoder is None:
            return x
        images = self.autoencoder.decode(x)
        return ((images.clamp(-1, 1) + 1) / 2).cpu()  # (n_samples, C, H, W)
