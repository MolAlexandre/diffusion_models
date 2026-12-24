import torch
import torch.nn as nn
import torch.nn.functional as F


class Attention(nn.Module):
    """
    softmax(Q Kᵀ / √d) V, à plusieurs têtes.
    Sans context : self-attention. Avec context : Q vient de x, K et V viennent du texte.
    """
    def __init__(self, dim: int, context_dim: int | None = None, num_heads: int = 8, bias: bool = False, causal: bool = False):
        super().__init__()
        self.num_heads = num_heads
        self.causal = causal    # True : un token ne lit que ceux d'avant (text encoder de CLIP)

        context_dim = dim if context_dim is None else context_dim
        self.to_q = nn.Linear(dim, dim, bias=bias)
        self.to_k = nn.Linear(context_dim, dim, bias=bias)
        self.to_v = nn.Linear(context_dim, dim, bias=bias)
        self.to_out = nn.Linear(dim, dim)

    def split_heads(self, x: torch.Tensor):
        B, N, D = x.shape
        return x.reshape(B, N, self.num_heads, D // self.num_heads).transpose(1, 2)  # (B, heads, N, d)

    def forward(self, x: torch.Tensor, context: torch.Tensor | None = None):
        context = x if context is None else context
        q = self.split_heads(self.to_q(x))          # (B, heads, N, d)
        k = self.split_heads(self.to_k(context))    # (B, heads, L, d)
        v = self.split_heads(self.to_v(context))    # (B, heads, L, d)

        y = F.scaled_dot_product_attention(q, k, v, is_causal=self.causal)  # la carte (N, L) n'est jamais stockée
        return self.to_out(y.transpose(1, 2).flatten(2))  # (B, N, dim)
