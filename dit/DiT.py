import torch 
import torch.nn as nn 
from dit.patch_embedding import PatchEmbedding, UnPatch, get_2d_sincos_pos_embed
from dit.dit_block import DiTBlock
from dit.time_embedding import TimestepEmbedding

class DiT(nn.Module):
    def __init__(self, 
                 embed_dim: int, 
                 num_dit_block: int, 
                 num_heads: int, 
                 H_latent: int,
                 W_latent: int,
                 patch_h: int,
                 patch_w: int,
                 ch_latent: int,
                 embed_time : int,
                 use_class: bool = False,
                 num_classes : int = 10
                 ):
        super().__init__()
        self.patch_embedding = PatchEmbedding(
                H_latent, W_latent, patch_h, patch_w, ch_latent, embed_dim
                )
        self.num_patches = self.patch_embedding.num_patches
        self.use_class = use_class

        grid_h = H_latent // patch_h
        grid_w = W_latent // patch_w
        pos_embed = get_2d_sincos_pos_embed(embed_dim, grid_h, grid_w)  # [1, N, D]
        self.register_buffer("positional_embedding", pos_embed)

        self.time_embed = TimestepEmbedding(embed_dim, embed_time)
        if use_class:
            self.class_embed = nn.Embedding(num_classes, embed_dim)

        self.DiT_blocks = nn.ModuleList(
            [DiTBlock(embed_dim, num_heads)
             for _ in range(num_dit_block)]
        )

        self.unpatch = UnPatch(H_latent, W_latent, patch_h, patch_w, ch_latent, embed_dim)
    
    def forward(self, x: torch.Tensor, t: torch.Tensor, class_label: torch.Tensor | None = None, context_mask: torch.Tensor | None = None, image_cond = None ):
        t = self.time_embed(t)
        if self.use_class and class_label is not None:
            y = self.class_embed(class_label)
            if context_mask is not None:
                y = y * (1 - context_mask.view(-1, 1))      # zeros out les labels droppés
            t = t + y
        
        x = self.patch_embedding(x)
        x = x + self.positional_embedding 

        for block in self.DiT_blocks:
            x = block(x, t)
        
        x = self.unpatch(x,t)

        return x