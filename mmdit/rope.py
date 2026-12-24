import torch
import torch.nn as nn


def text_image_ids(num_txt: int, grid_h: int, grid_w: int) -> torch.Tensor:
    """
    Position de chaque token, texte puis image : (L + N, 3).
    Axe 0 : libre (0 ici, il sert à numéroter une image de référence), axe 1 : ligne, axe 2 : colonne.
    Les tokens de texte sont tous en (0, 0, 0), comme dans FLUX.
    """
    ids = torch.zeros(grid_h, grid_w, 3)
    ids[..., 1] = torch.arange(grid_h)[:, None]
    ids[..., 2] = torch.arange(grid_w)[None, :]
    return torch.cat([torch.zeros(num_txt, 3), ids.reshape(-1, 3)])


class RoPE(nn.Module):
    """
    Rotary position embedding à plusieurs axes. Les dimensions d'une tête sont prises deux par deux,
    et chaque paire tourne d'un angle pos * ω. Chaque axe a sa part des dimensions (FLUX : 16 + 56 + 56 = 128).
    """
    def __init__(self, axes_dim: list[int], theta: float = 10_000.0):
        super().__init__()
        assert all(dim % 2 == 0 for dim in axes_dim), "on tourne des paires : chaque part doit être paire"
        self.axes_dim = axes_dim
        self.theta = theta

    def forward(self, ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        angles = []
        for axis, dim in enumerate(self.axes_dim):
            omega = self.theta ** (-torch.arange(0, dim, 2, device=ids.device) / dim)  # (dim/2,)
            angles.append(ids[:, axis, None] * omega)  # (L, dim/2)
        angles = torch.cat(angles, dim=-1)  # (L, head_dim/2)
        return angles.cos(), angles.sin()


def apply_rope(x: torch.Tensor, rope: tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
    """x : (B, num_heads, L, head_dim). Une rotation ne change pas la norme, et q·k ne voit que l'écart p' - p."""
    cos, sin = rope
    x1, x2 = x.float().unflatten(-1, (-1, 2)).unbind(-1)  # (B, num_heads, L, head_dim/2) chacun
    turned = torch.stack([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)
    return turned.flatten(-2).type_as(x)
