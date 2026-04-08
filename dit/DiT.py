import torch 
import torch.nn as nn 
from dit.patch_embedding import PatchEmbedding, UnPatch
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
                 embed_time : int
                 ):
        super().__init__()
        self.patch_embedding = PatchEmbedding(
                H_latent, W_latent, patch_h, patch_w, ch_latent, embed_dim
                )
        self.num_patches = self.patch_embedding.num_patches
        self.positional_embedding = nn.Parameter(torch.zeros(1, self.num_patches, embed_dim))

        self.time_embed = TimestepEmbedding(embed_dim, embed_time)

        self.DiT_blocks = nn.ModuleList(
            [DiTBlock(embed_dim, num_heads)
             for _ in range(num_dit_block)]
        )

        self.unpatch = UnPatch(H_latent, W_latent, patch_h, patch_w, ch_latent, embed_dim)
    
    def forward(self, x: torch.Tensor, t: torch.Tensor):
        t = self.time_embed(t)
        
        x = self.patch_embedding(x)
        x = x + self.positional_embedding

        for block in self.DiT_blocks:
            x = block(x, t)
        
        x = self.unpatch(x,t)

        return x