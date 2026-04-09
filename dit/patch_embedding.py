import torch
import torch.nn as nn
import numpy as np

def get_2d_sincos_pos_embed(embed_dim: int, grid_h: int, grid_w: int) -> torch.Tensor:
    """
    Génère un positional embedding 2D sin-cos fixe (non appris).
    Supporte les grilles rectangulaires (grid_h != grid_w).

    Returns: [1, grid_h * grid_w, embed_dim]  (float32)
    """
    assert embed_dim % 2 == 0
    half_dim = embed_dim // 2

    grid_h_arr = np.arange(grid_h, dtype=np.float32)
    grid_w_arr = np.arange(grid_w, dtype=np.float32)

    # w varie en premier (convention row-major)
    grid_w_2d, grid_h_2d = np.meshgrid(grid_w_arr, grid_h_arr)

    emb_h = _get_1d_sincos_embed(grid_h_2d.reshape(-1), half_dim)  # [N, half_dim]
    emb_w = _get_1d_sincos_embed(grid_w_2d.reshape(-1), half_dim)  # [N, half_dim]

    pos_embed = np.concatenate([emb_h, emb_w], axis=1)             # [N, embed_dim]
    return torch.from_numpy(pos_embed).float().unsqueeze(0)         # [1, N, embed_dim]


def _get_1d_sincos_embed(pos: np.ndarray, dim: int) -> np.ndarray:
    assert dim % 2 == 0
    omega = np.arange(dim // 2, dtype=np.float64) / (dim // 2)
    omega = 1.0 / (10000.0 ** omega)
    out = np.outer(pos.reshape(-1), omega)
    return np.concatenate([np.sin(out), np.cos(out)], axis=1).astype(np.float32)


class PatchEmbedding(nn.Module):
    """ latent VAE [B, ch_latent, H_latent, W_latent] -> tokens DiT [B, num_patches, embed_dim]"""
    def __init__(
        self,
        H_latent: int,
        W_latent: int,
        patch_h: int,
        patch_w: int,
        ch_latent: int = 4,
        embed_dim: int = 512, # dimension d'un token dans le Transformer
        use_norm: bool = False,
    ):
        super().__init__()

        self.H_latent = H_latent
        self.W_latent = W_latent
        self.patch_h = patch_h
        self.patch_w = patch_w

        # grille de patches : (grid_h, grid_w)
        self.grid_h = H_latent // patch_h
        self.grid_w = W_latent // patch_w
        self.num_patches = self.grid_h * self.grid_w  # nb total de tokens

        self.proj = nn.Conv2d(
            in_channels=ch_latent,
            out_channels=embed_dim,
            kernel_size=(patch_h, patch_w),
            stride=(patch_h, patch_w),
        )
        self.norm = nn.LayerNorm(embed_dim) if use_norm else None

    def forward(self, x: torch.Tensor):
        x = self.proj(x) # [B, ch_latent, H_latent, W_latent] -> [B, embed_dim, grid_h, grid_w]
        x = x.flatten(2) # [B, embed_dim, num_patches]
        x = x.transpose(1, 2) # [B, num_patches, embed_dim]

        if self.norm is not None:
            x = self.norm(x)

        return x
    
class UnPatch(nn.Module):
    def __init__(
        self,
        H_latent: int,
        W_latent: int,
        patch_h: int,
        patch_w: int,
        ch_latent: int = 4,
        embed_dim: int = 512,
    ):
        super().__init__()
        self.ch_latent = ch_latent
        self.H_latent = H_latent
        self.W_latent = W_latent
        self.patch_h = patch_h
        self.patch_w = patch_w


        # grille de patches 
        self.grid_h = H_latent // patch_h
        self.grid_w = W_latent // patch_w
        self.num_patches = self.grid_h * self.grid_w

        self.norm = nn.LayerNorm(embed_dim, elementwise_affine = False)
        self.linear = nn.Linear(embed_dim, patch_h * patch_w * ch_latent)

        self.adaLN_mlp = nn.Sequential(
            nn.SiLU(),
            nn.Linear(embed_dim, 2 * embed_dim),
        )
        # Initialisation Zero: bloc de sortie commence comme identité
        nn.init.zeros_(self.adaLN_mlp[-1].weight)
        nn.init.zeros_(self.adaLN_mlp[-1].bias)
        nn.init.zeros_(self.linear.weight)
        nn.init.zeros_(self.linear.bias)

    def forward(self, x: torch.Tensor, condition: torch.Tensor):
        B, _,_= x.shape
        gamma_f, beta_f = self.adaLN_mlp(condition).unsqueeze(1).chunk(2, dim=-1) # [B, 1, embed_dim] puis [B, 1, embed_dim] pour chaque
        x = (1 + gamma_f) * self.norm(x) + beta_f
        x = self.linear(x) # [B, N, patch_h * patch_w * ch_latent]
        x = x.view(
            B,
            self.grid_h,
            self.grid_w,
            self.patch_h,
            self.patch_w,
            self.ch_latent,
        )  # [B, Gh, Gw, ph, pw, ch_latent]

        x = x.permute(0, 5, 1, 3, 2, 4) 
        z_latent = x.reshape(
            B,
            self.ch_latent,
            self.H_latent,
            self.W_latent,
        )

        return z_latent
