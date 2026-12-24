import torch
from samplers.base import Sampler


class ProbabilityFlowODE(Sampler):
    """
    Remonter le temps sans hasard. Dans les coordonnées x̄ = x / a et ν = s / a, l'ODE se réduit à
        dx̄/dν = ε_θ(x_t, t)
    Euler y est exactement DDIM (η = 0). Heun corrige la pente avec un deuxième appel au réseau.
    """
    def __init__(self, model, scheduler, device: str = "cpu", spacing: str = "karras", clip: bool = True,
                 method: str = "heun"):
        super().__init__(model, scheduler, device, spacing, clip)
        self.method = method  # "euler" | "heun"

    def slope(self, x_bar: torch.Tensor, t: int):
        eps, _ = self.predict(self.a[t] * x_bar, t)  # le réseau attend x_t, pas x̄
        return eps

    @torch.no_grad()
    def sample(self, n_samples: int, shape: tuple, num_steps: int = 20):
        self.model.eval()
        ts = self.timesteps(num_steps)
        x_bar = torch.randn(n_samples, *shape, device=self.device) / self.a[ts[0]]

        for t, r in zip(ts, ts[1:] + [-1]):  # du niveau t au niveau r, plus bas ; -1 = l'image
            h = self.nu[r] - self.nu[t]  # négatif : le bruit diminue
            d = self.slope(x_bar, t)
            if self.method == "heun" and r >= 0:  # le réseau n'a jamais vu ν = 0
                d = (d + self.slope(x_bar + h * d, r)) / 2
            x_bar = x_bar + h * d

        return self.output(x_bar)  # à ν = 0, a = 1 : x̄ est l'image (n_samples, C, H, W)
