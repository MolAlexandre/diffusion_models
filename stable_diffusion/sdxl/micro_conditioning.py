import torch
import torch.nn as nn
import torch.nn.functional as F

from ddpm.u_net import SinusoidalPosEmb


class MicroConditioning(nn.Module):
    """Six nombres décrivent l'image : taille d'origine (h, l), coin du recadrage (haut, gauche), taille visée (h, l)."""
    def __init__(self, dim: int = 256):
        super().__init__()
        self.emb = SinusoidalPosEmb(dim)

    def forward(self, micro: torch.Tensor):
        B, n = micro.shape
        return self.emb(micro.flatten()).reshape(B, -1)     # (B, 6) -> (B, 6*dim) : chacun encodé comme un pas de temps


def perfect_image(n: int, size: int, device: str = "cpu"):
    """Ce qu'on demande à la génération : une image née à la bonne taille, et jamais recadrée."""
    return torch.tensor([[size, size, 0, 0, size, size]], device=device).repeat(n, 1)


def random_size_and_crop(x0: torch.Tensor, sizes=(12, 16, 24, 32), max_crop: int = 10):
    """
    Un vrai jeu de données mélange petites images agrandies (floues) et recadrages au hasard (sujets coupés).
    MNIST n'a ni l'un ni l'autre : on les ajoute, et on rend avec chaque image les six nombres qui le disent.
    """
    B, C, S, _ = x0.shape
    device = x0.device

    # Taille d'origine : on réduit puis on agrandit, l'image perd ses détails
    original = torch.tensor(sizes, device=device)[torch.randint(len(sizes), (B,), device=device)]
    x = x0.clone()
    for s in sizes:
        small = F.interpolate(x0, size=(s, s), mode="bilinear", antialias=True, align_corners=False)
        blurred = F.interpolate(small, size=(S, S), mode="bilinear", align_corners=False)
        x = torch.where((original == s).view(B, 1, 1, 1), blurred, x)

    # Recadrage, une fois sur deux : la fenêtre S×S commence en (top, left), le chiffre sort du cadre
    crop = torch.randint(0, max_crop + 1, (B, 2), device=device)
    crop = crop * (torch.rand(B, 1, device=device) < 0.5)
    padded = F.pad(x, (0, max_crop, 0, max_crop), value=-1.)
    rows = torch.arange(S, device=device) + crop[:, :1]     # (B, S)
    cols = torch.arange(S, device=device) + crop[:, 1:]     # (B, S)
    x = padded[torch.arange(B, device=device)[:, None, None], :, rows[:, :, None], cols[:, None, :]].permute(0, 3, 1, 2)

    target = torch.full((B,), S, device=device)
    return x, torch.stack([original, original, crop[:, 0], crop[:, 1], target, target], dim=1)  # (B, 6)
