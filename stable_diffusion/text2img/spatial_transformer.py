import torch
import torch.nn as nn
import torch.nn.functional as F

from stable_diffusion.utils.attention import Attention


class GEGLU(nn.Module):
    """MLP à porte : une moitié des canaux ouvre ou ferme l'autre moitié."""
    def __init__(self, dim: int, mlp_ratio: int = 4):
        super().__init__()
        self.proj_in = nn.Linear(dim, 2 * mlp_ratio * dim)
        self.proj_out = nn.Linear(mlp_ratio * dim, dim)

    def forward(self, x: torch.Tensor):
        a, gate = self.proj_in(x).chunk(2, dim=-1)  # (B, N, 4*dim) chacun
        return self.proj_out(a * F.gelu(gate))


class TransformerBlock(nn.Module):
    def __init__(self, dim: int, context_dim: int, num_heads: int):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.self_attn = Attention(dim, num_heads=num_heads)
        self.norm2 = nn.LayerNorm(dim)
        self.cross_attn = Attention(dim, context_dim, num_heads=num_heads)
        self.norm3 = nn.LayerNorm(dim)
        self.mlp = GEGLU(dim)

    def forward(self, x: torch.Tensor, context: torch.Tensor):
        x = x + self.self_attn(self.norm1(x))               # les positions se parlent : cohérence de l'image
        x = x + self.cross_attn(self.norm2(x), context)     # chaque position lit les mots qui la concernent
        x = x + self.mlp(self.norm3(x))
        return x


class SpatialTransformer(nn.Module):
    """Image → suite de positions → `depth` blocs → image. C'est la seule porte du texte dans le U-Net."""
    def __init__(self, channels: int, context_dim: int, num_heads: int = 8, depth: int = 1, groups: int = 32):
        super().__init__()
        self.norm = nn.GroupNorm(num_groups=groups, num_channels=channels, eps=1e-6)
        self.proj_in = nn.Linear(channels, channels)
        self.blocks = nn.ModuleList([TransformerBlock(channels, context_dim, num_heads) for _ in range(depth)])
        self.proj_out = nn.Linear(channels, channels)
        # Initialisation à zéro : au départ, le transformer ne change rien à l'image
        nn.init.zeros_(self.proj_out.weight)
        nn.init.zeros_(self.proj_out.bias)

    def forward(self, x: torch.Tensor, context: torch.Tensor):
        B, C, H, W = x.shape
        h = self.norm(x).flatten(2).transpose(1, 2)     # (B, C, H, W) -> (B, H*W, C)
        h = self.proj_in(h)
        for block in self.blocks:
            h = block(h, context)
        h = self.proj_out(h)
        return x + h.transpose(1, 2).reshape(B, C, H, W)
