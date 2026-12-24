import torch
import torch.nn as nn

class DiTBlock(nn.Module):
    def __init__(self, embed_dim: int, num_heads: int, mlp_ratio: float = 4.0):
        super().__init__()
        self.mlp_hidden_dim = int(embed_dim * mlp_ratio)
        self.norm1 = nn.LayerNorm(embed_dim, elementwise_affine=False)
        self.norm2 = nn.LayerNorm(embed_dim, elementwise_affine=False)

        self.attn = nn.MultiheadAttention(embed_dim, num_heads, batch_first=True)

        self.mlp = nn.Sequential(
            nn.Linear(embed_dim, self.mlp_hidden_dim),
            nn.GELU(),
            nn.Linear(self.mlp_hidden_dim, embed_dim)
        )

        self.adaLN_mlp = nn.Sequential(
            nn.SiLU(),
            nn.Linear(embed_dim, 6 * embed_dim)
        )
        # Initialisation à zero pour que le bloc commence comme une identité
        nn.init.zeros_(self.adaLN_mlp[-1].weight)
        nn.init.zeros_(self.adaLN_mlp[-1].bias)

    def forward(self, x : torch.Tensor, condition: torch.Tensor):

        gamma1, beta1, alpha1, gamma2, beta2, alpha2 = self.adaLN_mlp(condition).unsqueeze(1).chunk(6, dim=-1) # [B, 1, D] chacun
        # x : [B, N, D]
        x_norm1 = (1 + gamma1) * self.norm1(x) + beta1
        attn_out, _ = self.attn(x_norm1, x_norm1, x_norm1, need_weights=False)  # sans les poids : attention rapide sur GPU
        x = x + alpha1 * attn_out

        x_norm2 = (1 + gamma2) * self.norm2(x) + beta2
        mlp_out = self.mlp(x_norm2)
        x = x + alpha2 * mlp_out

        return x


