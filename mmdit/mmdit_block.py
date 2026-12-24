import torch
import torch.nn as nn
import torch.nn.functional as F
from mmdit.rope import apply_rope


class RMSNorm(nn.Module):
    """QK-norm : q et k ramenés à une norme fixe. Les scores ne peuvent plus exploser en précision mixte."""
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.scale = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor):
        h = x.float()  # x² déborde vite en float16
        h = h * torch.rsqrt(h.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (h * self.scale).type_as(x)


def split_heads(x: torch.Tensor, num_heads: int) -> torch.Tensor:
    return x.unflatten(-1, (num_heads, -1)).transpose(1, 2)  # (B, L, D) -> (B, num_heads, L, head_dim)


def attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, rope=None) -> torch.Tensor:
    if rope is not None:
        q, k = apply_rope(q, rope), apply_rope(k, rope)
    out = F.scaled_dot_product_attention(q, k, v)  # (B, num_heads, L, head_dim)
    return out.transpose(1, 2).flatten(2)  # (B, L, D)


class Stream(nn.Module):
    """
    Les poids d'une seule modalité (texte ou image). C'est un DiTBlock coupé en deux, avant et après l'attention :
    entre les deux, le MMDiTBlock réunit les q, k, v des deux flux.
    """
    def __init__(self, embed_dim: int, num_heads: int, mlp_ratio: float = 4.0, last: bool = False):
        super().__init__()
        self.num_heads = num_heads
        self.last = last  # le flux s'arrête à l'attention : ni projection de sortie, ni MLP

        self.norm1 = nn.LayerNorm(embed_dim, elementwise_affine=False, eps=1e-6)
        self.to_q = nn.Linear(embed_dim, embed_dim)
        self.to_k = nn.Linear(embed_dim, embed_dim)
        self.to_v = nn.Linear(embed_dim, embed_dim)
        self.norm_q = RMSNorm(embed_dim // num_heads)
        self.norm_k = RMSNorm(embed_dim // num_heads)

        if not last:
            mlp_hidden_dim = int(embed_dim * mlp_ratio)
            self.to_out = nn.Linear(embed_dim, embed_dim)
            self.norm2 = nn.LayerNorm(embed_dim, elementwise_affine=False, eps=1e-6)
            self.mlp = nn.Sequential(
                nn.Linear(embed_dim, mlp_hidden_dim),
                nn.GELU(approximate="tanh"),
                nn.Linear(mlp_hidden_dim, embed_dim)
            )

        self.adaLN_mlp = nn.Sequential(
            nn.SiLU(),
            nn.Linear(embed_dim, (2 if last else 6) * embed_dim)
        )
        # adaLN-Zero : les portes alpha valent 0, le bloc commence comme une identité
        nn.init.zeros_(self.adaLN_mlp[-1].weight)
        nn.init.zeros_(self.adaLN_mlp[-1].bias)

    def pre_attention(self, x: torch.Tensor, y: torch.Tensor):
        gamma1, beta1, *mod = self.adaLN_mlp(y).unsqueeze(1).chunk(2 if self.last else 6, dim=-1)  # [B, 1, D] chacun
        h = (1 + gamma1) * self.norm1(x) + beta1
        q = self.norm_q(split_heads(self.to_q(h), self.num_heads))  # [B, num_heads, L, head_dim]
        k = self.norm_k(split_heads(self.to_k(h), self.num_heads))
        v = split_heads(self.to_v(h), self.num_heads)
        return q, k, v, mod

    def post_attention(self, x: torch.Tensor, attn_out: torch.Tensor, mod: list[torch.Tensor]):
        alpha1, gamma2, beta2, alpha2 = mod
        x = x + alpha1 * self.to_out(attn_out)
        x = x + alpha2 * self.mlp((1 + gamma2) * self.norm2(x) + beta2)
        return x


class MMDiTBlock(nn.Module):
    """Le bloc double-stream de SD3 : deux jeux de poids, une seule attention sur les L + N tokens."""
    def __init__(self, embed_dim: int, num_heads: int, mlp_ratio: float = 4.0, last: bool = False):
        super().__init__()
        self.last = last  # dernier bloc : l'image lit encore le texte (k, v), mais le texte ne ressort pas
        self.txt = Stream(embed_dim, num_heads, mlp_ratio, last=last)
        self.img = Stream(embed_dim, num_heads, mlp_ratio)

    def forward(self, txt: torch.Tensor, img: torch.Tensor, y: torch.Tensor, rope=None):
        # txt : [B, L, D], img : [B, N, D], y : [B, D] (temps + résumé du texte)
        q_txt, k_txt, v_txt, mod_txt = self.txt.pre_attention(txt, y)
        q_img, k_img, v_img, mod_img = self.img.pre_attention(img, y)

        q = torch.cat([q_txt, q_img], dim=2)  # [B, num_heads, L + N, head_dim]
        k = torch.cat([k_txt, k_img], dim=2)
        v = torch.cat([v_txt, v_img], dim=2)
        attn_out = attention(q, k, v, rope)  # [B, L + N, D] : le texte lit l'image, et l'image lit le texte
        attn_txt, attn_img = attn_out.split([txt.shape[1], img.shape[1]], dim=1)

        img = self.img.post_attention(img, attn_img, mod_img)
        txt = None if self.last else self.txt.post_attention(txt, attn_txt, mod_txt)
        return txt, img
