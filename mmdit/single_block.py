import torch
import torch.nn as nn
from mmdit.mmdit_block import RMSNorm, attention, split_heads


class SingleBlock(nn.Module):
    """
    Le bloc single-stream de FLUX. Texte et image ne font plus qu'une suite, avec les mêmes poids.
    Attention et MLP partent de la même entrée, en parallèle : une projection à l'entrée, une à la sortie.
    """
    def __init__(self, embed_dim: int, num_heads: int, mlp_ratio: float = 4.0):
        super().__init__()
        self.num_heads = num_heads
        self.mlp_hidden_dim = int(embed_dim * mlp_ratio)
        self.sizes = [embed_dim, embed_dim, embed_dim, self.mlp_hidden_dim]  # q, k, v, entrée du MLP

        self.norm = nn.LayerNorm(embed_dim, elementwise_affine=False, eps=1e-6)
        self.linear_in = nn.Linear(embed_dim, sum(self.sizes))
        self.norm_q = RMSNorm(embed_dim // num_heads)
        self.norm_k = RMSNorm(embed_dim // num_heads)
        self.act = nn.GELU(approximate="tanh")
        self.linear_out = nn.Linear(embed_dim + self.mlp_hidden_dim, embed_dim)

        # une seule branche, donc un seul triplet (gamma, beta, alpha)
        self.adaLN_mlp = nn.Sequential(
            nn.SiLU(),
            nn.Linear(embed_dim, 3 * embed_dim)
        )
        nn.init.zeros_(self.adaLN_mlp[-1].weight)
        nn.init.zeros_(self.adaLN_mlp[-1].bias)

    def forward(self, x: torch.Tensor, y: torch.Tensor, rope=None):
        # x : [B, L + N, D]
        gamma, beta, alpha = self.adaLN_mlp(y).unsqueeze(1).chunk(3, dim=-1)  # [B, 1, D] chacun
        h = (1 + gamma) * self.norm(x) + beta

        q, k, v, h_mlp = self.linear_in(h).split(self.sizes, dim=-1)
        q = self.norm_q(split_heads(q, self.num_heads))  # [B, num_heads, L + N, head_dim]
        k = self.norm_k(split_heads(k, self.num_heads))
        attn_out = attention(q, k, split_heads(v, self.num_heads), rope)  # [B, L + N, D]

        return x + alpha * self.linear_out(torch.cat([attn_out, self.act(h_mlp)], dim=-1))
