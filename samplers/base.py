import torch
import torch.nn as nn
from ddpm.noise_scheduler import NoiseScheduler


class Sampler:
    """
    Le même réseau de bruit ε_θ(x_t, t), d'autres façons de descendre du bruit à l'image.
    Les niveaux sont ceux de l'entraînement : x_t = a_t x0 + s_t ε, avec a_t = √ᾱ et s_t = √(1-ᾱ).
    """
    def __init__(self, model: nn.Module, scheduler: NoiseScheduler, device: str = "cpu",
                 spacing: str = "uniform", clip: bool = True):
        self.model = model
        self.device = device
        self.spacing = spacing  # placement des pas : "uniform" | "karras" | "logsnr"
        self.clip = clip        # borner x̂0 dans [-1, 1] : vrai pour des pixels, pas pour un latent

        # alpha_cumprod[0] est ᾱ_1, le niveau le moins bruité. On ajoute l'image propre (ᾱ_0 = 1) à la fin :
        # l'indice -1 la désigne, et les formules restent les mêmes jusqu'au dernier pas.
        self.T = len(scheduler.alpha_cumprod)
        one, zero = torch.ones(1, device=device), torch.zeros(1, device=device)
        self.a = torch.cat([scheduler.sqrt_alpha_cumprod, one])
        self.s = torch.cat([scheduler.sqrt_one_minus_alpha_cumprod, zero])
        self.nu = self.s / self.a  # bruit relatif : le σ de Karras et al.

    def timesteps(self, num_steps: int, rho: float = 7.0) -> list:
        """Indices décroissants, de T-1 à 0."""
        u = torch.linspace(0, 1, num_steps, device=self.device)
        if self.spacing == "uniform":
            t = ((1 - u) * (self.T - 1)).round().long()
        else:
            nu = self.nu[:self.T]
            if self.spacing == "karras":    # pas serrés près de l'image (Karras et al., 2022, éq. 5)
                target = (nu[-1] ** (1 / rho) + u * (nu[0] ** (1 / rho) - nu[-1] ** (1 / rho))) ** rho
            else:                           # "logsnr" : réguliers en log(a/s) = -log ν
                target = (nu[-1].log() + u * (nu[0].log() - nu[-1].log())).exp()
            # le réseau n'a appris que des t entiers : on prend le niveau appris le plus proche
            t = (nu.log()[None, :] - target.log()[:, None]).abs().argmin(dim=1)
        return sorted(set(t.tolist()), reverse=True)  # deux niveaux confondus ne comptent qu'une fois

    def predict(self, x: torch.Tensor, t: int):
        """Un appel au réseau : le bruit prédit, et l'image x̂0 qui va avec."""
        t_batch = torch.full((x.shape[0],), t, device=self.device, dtype=torch.long)
        eps = self.model(x, t_batch)
        x0 = (x - self.s[t] * eps) / self.a[t]
        if self.clip:
            x0 = x0.clamp(-1, 1)
            eps = (x - self.a[t] * x0) / self.s[t]
        return eps, x0

    def output(self, x: torch.Tensor):
        """Pixels : images dans [0, 1]. Latent : rendu tel quel, à décoder."""
        return ((x.clamp(-1, 1) + 1) / 2).cpu() if self.clip else x
