import torch
from samplers.base import Sampler


class ReverseSDE(Sampler):
    """
    Remonter le temps avec du hasard (Song et al., 2020), par Euler-Maruyama :
        dx = [-½ β x - β ∇log p_t(x)] dt + √β dw
    """
    def __init__(self, model, scheduler, device: str = "cpu", spacing: str = "uniform", clip: bool = True,
                 langevin_steps: int = 0, snr: float = 0.16):
        super().__init__(model, scheduler, device, spacing, clip)
        self.langevin_steps = langevin_steps  # pas de Langevin à chaque niveau, 0 = pas de correcteur
        self.snr = snr

    def score(self, x: torch.Tensor, t: int):
        """∇log p_t(x) = -ε / √(1-ᾱ) : une flèche vers les images plus probables."""
        eps, _ = self.predict(x, t)
        return -eps / self.s[t]

    def langevin(self, x: torch.Tensor, t: int):
        """x ← x + δ ∇log p + √(2δ) z : corrige x sans changer de niveau de bruit."""
        score = self.score(x, t)
        z = torch.randn_like(x)
        # δ réglé pour que la flèche pèse snr fois le bruit (Song et al., algorithme 5)
        ratio = z.flatten(1).norm(dim=1).mean() / score.flatten(1).norm(dim=1).mean()
        delta = 2 * (self.a[t] / self.a[t - 1]) ** 2 * (self.snr * ratio) ** 2
        return x + delta * score + (2 * delta).sqrt() * z

    @torch.no_grad()
    def sample(self, n_samples: int, shape: tuple, num_steps: int = 1000):
        self.model.eval()
        x = torch.randn(n_samples, *shape, device=self.device)
        ts = self.timesteps(num_steps)

        for t, r in zip(ts, ts[1:] + [-1]):  # du niveau t au niveau r, plus bas ; -1 = l'image
            B = 2 * (self.a[r] / self.a[t]).log()  # ∫β entre les deux niveaux, car ᾱ = exp(-∫β)
            x = x + B * (0.5 * x + self.score(x, t))
            if r >= 0:  # pas de bruit neuf au dernier pas
                x = x + B.sqrt() * torch.randn_like(x)
                for _ in range(self.langevin_steps):
                    x = self.langevin(x, r)

        return self.output(x)  # (n_samples, C, H, W)
