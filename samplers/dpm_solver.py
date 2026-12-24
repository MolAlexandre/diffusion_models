import torch
from samplers.base import Sampler


class DPMSolverPP(Sampler):
    """
    DPM-Solver++ 2M (Lu et al., 2022) : la partie linéaire de l'ODE est intégrée exactement,
    et x̂0 est prolongé en ligne droite à partir du pas précédent. Un seul appel par pas.
    À l'ordre 1, c'est DDIM (η = 0).
    """
    def __init__(self, model, scheduler, device: str = "cpu", spacing: str = "logsnr", clip: bool = True,
                 order: int = 2):
        super().__init__(model, scheduler, device, spacing, clip)
        self.order = order
        self.lam = (self.a / self.s).log()  # demi log-SNR, infini pour l'image propre

    @torch.no_grad()
    def sample(self, n_samples: int, shape: tuple, num_steps: int = 20):
        self.model.eval()
        x = torch.randn(n_samples, *shape, device=self.device)
        ts = self.timesteps(num_steps)
        x0_prev, h_prev = None, None

        for t, r in zip(ts, ts[1:] + [-1]):  # du niveau t au niveau r, plus bas ; -1 = l'image
            _, x0 = self.predict(x, t)
            h = self.lam[r] - self.lam[t]

            D = x0
            if self.order == 2 and x0_prev is not None and r >= 0:  # ordre 1 au premier et au dernier pas
                D = x0 + h / (2 * h_prev) * (x0 - x0_prev)
            x = self.s[r] / self.s[t] * x - self.a[r] * torch.expm1(-h) * D

            x0_prev, h_prev = x0, h

        return self.output(x)  # (n_samples, C, H, W)
