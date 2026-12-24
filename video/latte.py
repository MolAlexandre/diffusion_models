import numpy as np
import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint
from dit.dit_block import DiTBlock
from dit.patch_embedding import PatchEmbedding, UnPatch, get_2d_sincos_pos_embed, _get_1d_sincos_embed
from dit.time_embedding import TimestepEmbedding


class Latte(nn.Module):
    """
    Latte, variante 1 : un DiT dont les blocs alternent, un pour l'espace, un pour le temps.
    Les blocs sont ceux du DiT d'images. Seule la forme du tenseur change :
      (B·F, P, D) : chaque image est une suite de P patchs
      (B·P, F, D) : chaque patch est une suite de F instants
    """
    def __init__(self,
                 embed_dim: int,
                 num_blocks: int,           # spatiaux + temporels
                 num_heads: int,
                 num_frames: int,
                 H_latent: int,
                 W_latent: int,
                 patch_h: int,
                 patch_w: int,
                 ch_latent: int,
                 embed_time: int = 256,
                 num_classes: int | None = None,
                 use_checkpoint: bool = False
                 ):
        super().__init__()
        assert num_blocks % 2 == 0, "les blocs vont par deux : espace, temps"
        self.use_checkpoint = use_checkpoint
        self.patch_embedding = PatchEmbedding(H_latent, W_latent, patch_h, patch_w, ch_latent, embed_dim)
        self.time_embed = TimestepEmbedding(embed_dim, embed_time)
        self.class_embed = nn.Embedding(num_classes, embed_dim) if num_classes is not None else None

        spatial_pos = get_2d_sincos_pos_embed(embed_dim, H_latent // patch_h, W_latent // patch_w)
        temporal_pos = torch.from_numpy(_get_1d_sincos_embed(np.arange(num_frames), embed_dim)).unsqueeze(0)
        self.register_buffer("spatial_pos_embed", spatial_pos)  # [1, P, D]
        self.register_buffer("temporal_pos_embed", temporal_pos)  # [1, F, D]

        self.spatial_blocks = nn.ModuleList([DiTBlock(embed_dim, num_heads) for _ in range(num_blocks // 2)])
        self.temporal_blocks = nn.ModuleList([DiTBlock(embed_dim, num_heads) for _ in range(num_blocks // 2)])
        self.unpatch = UnPatch(H_latent, W_latent, patch_h, patch_w, ch_latent, embed_dim)

    def run(self, block: nn.Module, *args):
        if self.use_checkpoint and self.training:
            return checkpoint(block, *args, use_reentrant=False)
        return block(*args)

    def forward(self, x: torch.Tensor, t: torch.Tensor, labels: torch.Tensor | None = None,
                context_mask: torch.Tensor | None = None, num_images: int = 0):
        # x : [B, N, C, H, W], t : [B], labels : [B, N, num_digits]
        # N = F + num_images : les F images du clip, puis des images isolées qui ne connaissent que l'espace
        B, N = x.shape[:2]
        F = N - num_images

        c = self.time_embed(t).unsqueeze(1).expand(B, N, -1)  # [B, N, D]
        if self.class_embed is not None and labels is not None:
            y = self.class_embed(labels).sum(dim=2)  # la somme des chiffres présents, sans ordre
            if context_mask is not None:
                y = y * (1 - context_mask.view(-1, 1, 1))  # 1 = label retiré, pour le CFG
            c = c + y

        x = self.patch_embedding(x.flatten(0, 1)) + self.spatial_pos_embed  # [B·N, P, D]
        P = x.shape[1]
        c_space = c.flatten(0, 1)  # [B·N, D]
        c_time = c[:, 0].repeat_interleave(P, dim=0)  # [B·P, D]

        for i, (spatial_block, temporal_block) in enumerate(zip(self.spatial_blocks, self.temporal_blocks)):
            x = self.run(spatial_block, x, c_space)

            x = x.unflatten(0, (B, N)).transpose(1, 2).flatten(0, 1)  # [B·N, P, D] -> [B·P, N, D]
            clip, images = x[:, :F], x[:, F:]
            if i == 0:
                clip = clip + self.temporal_pos_embed[:, :F]  # une seule fois, avant le premier bloc temporel
            clip = self.run(temporal_block, clip, c_time)
            x = torch.cat([clip, images], dim=1)
            x = x.unflatten(0, (B, P)).transpose(1, 2).flatten(0, 1)  # [B·P, N, D] -> [B·N, P, D]

        x = self.unpatch(x, c_space)  # [B·N, C, H, W]
        return x.unflatten(0, (B, N))
