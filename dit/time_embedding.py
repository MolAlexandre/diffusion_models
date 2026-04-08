import math
import torch
import torch.nn as nn


def sinusoidal_embedding(timesteps: torch.Tensor, embed_time: int, max_period: int = 10_000) -> torch.Tensor:
    """timesteps [B] (entiers entre 0 et T-1) -> time embedding [B, embed_time]"""
    half = embed_time // 2

    # fréquences log-uniformes entre 1 et 1/max_period : [half]
    freqs = torch.exp(
        -math.log(max_period) * torch.arange(0, half, device=timesteps.device) / (half - 1)
    )

    # [B, 1] * [1, half] → [B, half] : argument ω_i * t pour chaque fréquence
    args = timesteps.float().unsqueeze(1) * freqs.unsqueeze(0)   # [B, half]

    # concaténation cos + sin → [B, embed_time]
    emb = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)  # [B, 2*half]

    # si embed_time est impair, on padde d'un zéro
    if emb.shape[-1] < embed_time:
        pad = embed_time - emb.shape[-1]
        emb = torch.cat([emb, torch.zeros(emb.shape[0], pad, device=emb.device)], dim=-1)

    return emb  # [B, embed_time]


class TimestepEmbedding(nn.Module):
    def __init__(self, embed_dim: int, embed_time: int = 256) -> None:
        super().__init__()
        self.embed_time = embed_time

        # MLP : [B, embed_time] → [B, embed_dim]
        self.mlp = nn.Sequential(
            nn.Linear(embed_time, embed_dim, bias=True),
            nn.SiLU(),
            nn.Linear(embed_dim, embed_dim, bias=True),
        )

    def forward(self, t: torch.Tensor):
        t_freq = sinusoidal_embedding(t, self.embed_time)
        t_emb  = self.mlp(t_freq)
        return t_emb  # [B, embed_dim]