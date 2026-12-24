import torch
import torch.nn as nn
from ddpm.u_net import AttentionBlock, SinusoidalPosEmb, UNet

# L'autre route vers la vidéo, celle de Stable Video Diffusion : on garde un U-Net d'images déjà entraîné,
# et on glisse une couche temporelle derrière chaque couche spatiale.


class TimeMixer(nn.Module):
    """h' = α h_space + (1 - α) h_time, avec α = sigmoid(w) : un seul nombre appris dose le temps."""
    def __init__(self, w: float = 0.5):
        super().__init__()
        self.w = nn.Parameter(torch.tensor(w))

    def forward(self, h_space: torch.Tensor, h_time: torch.Tensor):
        alpha = torch.sigmoid(self.w)
        return alpha * h_space + (1 - alpha) * h_time


class TemporalResBlock(nn.Module):
    """Un ResNetBlock dont les convolutions 3×1×1 ne voient que le temps : l'image d'avant et celle d'après."""
    def __init__(self, channels: int, dim_emb_time: int, groups: int = 8):
        super().__init__()
        self.resnet_1 = nn.Sequential(
            nn.GroupNorm(num_groups=groups, num_channels=channels),
            nn.SiLU(),
            nn.Conv3d(channels, channels, kernel_size=(3, 1, 1), padding=(1, 0, 0))
        )
        self.time_embedding = nn.Sequential(
            nn.SiLU(),
            nn.Linear(dim_emb_time, channels)
        )
        self.resnet_2 = nn.Sequential(
            nn.GroupNorm(num_groups=groups, num_channels=channels),
            nn.SiLU(),
            nn.Conv3d(channels, channels, kernel_size=(3, 1, 1), padding=(1, 0, 0))
        )
        # Sortie à zéro : au départ h_time = h_space, le mélange ne change rien au modèle d'images
        nn.init.zeros_(self.resnet_2[-1].weight)
        nn.init.zeros_(self.resnet_2[-1].bias)
        self.mixer = TimeMixer()

    def forward(self, h: torch.Tensor, t_emb: torch.Tensor, num_frames: int):
        if num_frames == 1:
            return h  # une image isolée n'a pas de temps : α = 1
        x = h.unflatten(0, (-1, num_frames)).transpose(1, 2)  # (B·F, C, H, W) -> (B, C, F, H, W)
        emb = self.time_embedding(t_emb).unflatten(0, (-1, num_frames)).transpose(1, 2)  # (B, C, F)
        y = self.resnet_1(x) + emb[..., None, None]
        y = self.resnet_2(y).transpose(1, 2).flatten(0, 1)  # (B·F, C, H, W)
        return self.mixer(h, h + y)


class TemporalAttentionBlock(nn.Module):
    """Chaque case de la carte regarde la même case aux autres instants : (B·H·W, F, C)."""
    def __init__(self, channels: int, num_heads: int = 4):
        super().__init__()
        self.frame_embed = nn.Sequential(  # le numéro de l'image, encodé comme un timestep
            SinusoidalPosEmb(channels),
            nn.Linear(channels, channels * 4),
            nn.SiLU(),
            nn.Linear(channels * 4, channels)
        )
        self.norm1 = nn.LayerNorm(channels)
        self.attention = nn.MultiheadAttention(embed_dim=channels, num_heads=num_heads, batch_first=True)
        self.norm2 = nn.LayerNorm(channels)
        self.mlp = nn.Sequential(
            nn.Linear(channels, channels * 4),
            nn.GELU(),
            nn.Linear(channels * 4, channels)
        )
        self.proj_out = nn.Linear(channels, channels)
        nn.init.zeros_(self.proj_out.weight)  # même précaution que plus haut
        nn.init.zeros_(self.proj_out.bias)
        self.mixer = TimeMixer()

    def forward(self, h: torch.Tensor, num_frames: int):
        if num_frames == 1:
            return h
        BF, C, H, W = h.shape
        x = h.reshape(-1, num_frames, C, H * W).permute(0, 3, 1, 2).flatten(0, 1)  # (B·H·W, F, C)
        x = x + self.frame_embed(torch.arange(num_frames, device=h.device))

        y = self.norm1(x)
        x = x + self.attention(y, y, y, need_weights=False)[0]
        x = x + self.mlp(self.norm2(x))
        y = self.proj_out(x)

        y = y.unflatten(0, (-1, H * W)).permute(0, 2, 3, 1).reshape(BF, C, H, W)  # (B·F, C, H, W)
        return self.mixer(h, h + y)


class TemporalLayers(nn.Module):
    """Les couches temporelles d'un DownBlock ou d'un UpBlock : une par ResNetBlock, une par AttentionBlock."""
    def __init__(self, block: nn.Module, dim_time: int, groups: int, num_heads: int):
        super().__init__()
        self.resnets = nn.ModuleList([
            TemporalResBlock(resnet.resnet_1[-1].out_channels, dim_time, groups)
            for resnet in block.resnets
        ])
        has_attention = isinstance(block.attn, AttentionBlock)
        self.attn = TemporalAttentionBlock(block.attn.attention.embed_dim, num_heads) if has_attention else None


class VideoUNet(nn.Module):
    """
    x : (B, F, C, H, W) -> (B, F, C, H, W). Le U-Net d'images traite les F images comme un batch,
    les couches temporelles les relient. Avec F = 1, on retrouve exactement le modèle d'images.
    """
    def __init__(self, unet: UNet, freeze: bool = True, groups: int = 8, num_heads: int = 4):
        super().__init__()
        self.unet = unet
        if freeze:  # seules les couches temporelles apprennent ; SVD, lui, affine ensuite tout le réseau
            self.unet.requires_grad_(False)

        dim_time = unet.time_mlp[-1].out_features
        channels = unet.bottleneck.attn.attention.embed_dim
        self.temporal_downs = nn.ModuleList([TemporalLayers(b, dim_time, groups, num_heads) for b in unet.downs])
        self.temporal_mid_1 = TemporalResBlock(channels, dim_time, groups)
        self.temporal_mid_attn = TemporalAttentionBlock(channels, num_heads)
        self.temporal_mid_2 = TemporalResBlock(channels, dim_time, groups)
        self.temporal_ups = nn.ModuleList([TemporalLayers(b, dim_time, groups, num_heads) for b in unet.ups])

    @staticmethod
    def run_layers(block: nn.Module, temporal: TemporalLayers, x: torch.Tensor, t_emb: torch.Tensor, F: int):
        for resnet, temporal_resnet in zip(block.resnets, temporal.resnets):
            x = temporal_resnet(resnet(x, t_emb), t_emb, F)  # l'espace, puis le temps
        x = block.attn(x)
        return temporal.attn(x, F) if temporal.attn is not None else x

    def forward(self, x: torch.Tensor, t: torch.Tensor):
        B, F = x.shape[:2]
        t_emb = self.unet.time_mlp(t).repeat_interleave(F, dim=0)  # (B·F, dim_time) : un même t pour tout le clip
        x = self.unet.init_conv(x.flatten(0, 1))  # (B·F, C, H, W)

        skips = []
        for down, temporal in zip(self.unet.downs, self.temporal_downs):
            x = self.run_layers(down, temporal, x, t_emb, F)
            skips.append(x)
            x = down.downsample(x)

        x = self.temporal_mid_1(self.unet.bottleneck.resnet_1(x, t_emb), t_emb, F)
        x = self.temporal_mid_attn(self.unet.bottleneck.attn(x), F)
        x = self.temporal_mid_2(self.unet.bottleneck.resnet_2(x, t_emb), t_emb, F)

        for up, temporal in zip(self.unet.ups, self.temporal_ups):
            x = torch.cat([up.upsample(x), skips.pop()], dim=1)
            x = self.run_layers(up, temporal, x, t_emb, F)

        return self.unet.final_conv(x).unflatten(0, (B, F))
