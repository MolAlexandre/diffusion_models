import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint
from dit.patch_embedding import PatchEmbedding, UnPatch, get_2d_sincos_pos_embed
from dit.time_embedding import TimestepEmbedding
from mmdit.mmdit_block import MMDiTBlock
from mmdit.rope import RoPE, text_image_ids
from mmdit.single_block import SingleBlock


class MMDiT(nn.Module):
    """
    Un DiT où texte et image se lisent l'un l'autre. Deux réglages suffisent pour passer d'un modèle à l'autre :
      - SD3  : num_single = 0, pos_embed = "sincos" (ou "learned"), ajoutée une fois aux patchs
      - FLUX : num_single > 0, pos_embed = "rope", appliquée à q et k dans chaque bloc
    """
    def __init__(self,
                 embed_dim: int,
                 num_double: int,
                 num_single: int,
                 num_heads: int,
                 H_latent: int,
                 W_latent: int,
                 patch_h: int,
                 patch_w: int,
                 ch_latent: int,
                 dim_context: int,          # dim d'un token du text encoder
                 dim_pooled: int,           # dim du vecteur global du texte
                 embed_time: int = 256,
                 mlp_ratio: float = 4.0,
                 pos_embed: str = "sincos",
                 axes_dim: list[int] | None = None,
                 use_checkpoint: bool = False
                 ):
        super().__init__()
        self.use_checkpoint = use_checkpoint
        self.patch_embedding = PatchEmbedding(H_latent, W_latent, patch_h, patch_w, ch_latent, embed_dim)
        self.context_proj = nn.Linear(dim_context, embed_dim)
        self.time_embed = TimestepEmbedding(embed_dim, embed_time)
        self.pooled_embed = nn.Sequential(
            nn.Linear(dim_pooled, embed_dim),
            nn.SiLU(),
            nn.Linear(embed_dim, embed_dim)
        )

        grid_h, grid_w = H_latent // patch_h, W_latent // patch_w
        self.grid = (grid_h, grid_w)
        self.pos_embed = pos_embed
        if pos_embed == "sincos":
            self.register_buffer("positional_embedding", get_2d_sincos_pos_embed(embed_dim, grid_h, grid_w))  # [1, N, D]
        elif pos_embed == "learned":
            self.positional_embedding = nn.Parameter(torch.randn(1, grid_h * grid_w, embed_dim) * 0.02)
        elif pos_embed == "rope":
            assert sum(axes_dim) == embed_dim // num_heads, "les axes se partagent les dimensions d'une tête"
            self.rope = RoPE(axes_dim)
        else:
            raise ValueError(f"pos_embed inconnu : {pos_embed}")

        # Sans bloc simple derrière, le texte ne sert plus à rien après le dernier bloc double
        self.double_blocks = nn.ModuleList([
            MMDiTBlock(embed_dim, num_heads, mlp_ratio, last=(num_single == 0 and i == num_double - 1))
            for i in range(num_double)
        ])
        self.single_blocks = nn.ModuleList([
            SingleBlock(embed_dim, num_heads, mlp_ratio)
            for _ in range(num_single)
        ])
        self.unpatch = UnPatch(H_latent, W_latent, patch_h, patch_w, ch_latent, embed_dim)

    def run(self, block: nn.Module, *args):
        # Gradient checkpointing : on recalcule le bloc au retour au lieu de garder ses activations
        if self.use_checkpoint and self.training:
            return checkpoint(block, *args, use_reentrant=False)
        return block(*args)

    def forward(self, x: torch.Tensor, t: torch.Tensor, context: torch.Tensor, pooled: torch.Tensor):
        # x : [B, C, H, W], t : [B] entre 0 et 1000, context : [B, L, dim_context], pooled : [B, dim_pooled]
        y = self.time_embed(t) + self.pooled_embed(pooled)  # [B, D] : module tous les blocs
        txt = self.context_proj(context)  # [B, L, D]
        img = self.patch_embedding(x)  # [B, N, D]

        rope = None
        if self.pos_embed == "rope":
            rope = self.rope(text_image_ids(txt.shape[1], *self.grid).to(x.device))
        else:
            img = img + self.positional_embedding

        for block in self.double_blocks:
            txt, img = self.run(block, txt, img, y, rope)

        if len(self.single_blocks) > 0:
            num_txt = txt.shape[1]
            tokens = torch.cat([txt, img], dim=1)  # [B, L + N, D] : les deux flux fusionnent
            for block in self.single_blocks:
                tokens = self.run(block, tokens, y, rope)
            img = tokens[:, num_txt:]

        return self.unpatch(img, y)  # [B, C, H, W]
