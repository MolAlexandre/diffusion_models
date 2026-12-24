import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from ddpm.u_net import SinusoidalPosEmb, ResNetBlock
from stable_diffusion.text2img.spatial_transformer import SpatialTransformer

# Les tailles de Stable Diffusion 1.5 : UNetText(**SD15), 859,5 M de paramètres
SD15 = dict(model_ch=320, channel_mult=[1, 2, 4, 4], depths=[1, 1, 1, 0], mid_depth=1, context_dim=768, num_heads=8)


class ResTransformerBlock(nn.Module):
    """Le temps entre par le ResNetBlock (addition), le texte par le transformer (attention)."""
    def __init__(self, in_ch: int, out_ch: int, dim_time: int, context_dim: int, depth: int, num_heads: int, groups: int, use_checkpoint: bool):
        super().__init__()
        self.use_checkpoint = use_checkpoint
        self.resnet = ResNetBlock(in_ch, out_ch, dim_time, groups)
        # Dernière convolution à zéro : le bloc commence par laisser passer son entrée
        nn.init.zeros_(self.resnet.resnet_2[-1].weight)
        nn.init.zeros_(self.resnet.resnet_2[-1].bias)
        self.transformer = SpatialTransformer(out_ch, context_dim, num_heads, depth, groups) if depth > 0 else None

    def run(self, x: torch.Tensor, t_emb: torch.Tensor, context: torch.Tensor):
        x = self.resnet(x, t_emb)
        return self.transformer(x, context) if self.transformer is not None else x

    def forward(self, x: torch.Tensor, t_emb: torch.Tensor, context: torch.Tensor):
        if self.use_checkpoint and self.training:
            # On ne garde pas les activations du bloc, on les recalcule au retour : moins de mémoire, plus de calcul
            return checkpoint(self.run, x, t_emb, context, use_reentrant=False)
        return self.run(x, t_emb, context)


class Upsample(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.conv = nn.Conv2d(channels, channels, kernel_size=3, padding=1)

    def forward(self, x: torch.Tensor):
        return self.conv(F.interpolate(x, scale_factor=2, mode="nearest"))  # moins de damiers qu'une convolution transposée


class UNetText(nn.Module):
    """
    Le U-Net de Stable Diffusion : un skip par bloc, et du texte lu par cross-attention.
    depths : nombre de blocs transformer à chaque étage, 0 pour s'en passer.
    vector_dim : largeur d'un vecteur global ajouté au temps (SDXL), None sinon.
    """
    def __init__(self, in_ch: int = 4, out_ch: int = 4, model_ch: int = 128,
                 channel_mult=[1, 2, 2], depths=[1, 1, 0], mid_depth: int = 1,
                 num_res_blocks: int = 2, context_dim: int = 256,
                 num_heads: int = 8, head_dim: int | None = None,
                 vector_dim: int | None = None, groups: int = 32, use_checkpoint: bool = False):
        super().__init__()
        dim_time = 4 * model_ch
        self.time_mlp = nn.Sequential(
            SinusoidalPosEmb(model_ch),
            nn.Linear(model_ch, dim_time),
            nn.SiLU(),
            nn.Linear(dim_time, dim_time)
        )
        self.vector_mlp = nn.Sequential(
            nn.Linear(vector_dim, dim_time),
            nn.SiLU(),
            nn.Linear(dim_time, dim_time)
        ) if vector_dim is not None else None

        def block(in_ch: int, out_ch: int, depth: int):
            heads = num_heads if head_dim is None else out_ch // head_dim
            return ResTransformerBlock(in_ch, out_ch, dim_time, context_dim, depth, heads, groups, use_checkpoint)

        last = len(channel_mult) - 1
        ch = model_ch
        self.init_conv = nn.Conv2d(in_ch, ch, kernel_size=3, padding=1)
        skip_chs = [ch]     # canaux de chaque skip, dans l'ordre où la descente les produit

        self.downs = nn.ModuleList()            # une liste de blocs par étage
        self.downsamples = nn.ModuleList()
        for i, mult in enumerate(channel_mult):
            blocks = nn.ModuleList()
            for _ in range(num_res_blocks):
                blocks.append(block(ch, mult * model_ch, depths[i]))
                ch = mult * model_ch
                skip_chs.append(ch)
            self.downs.append(blocks)
            if i < last:
                self.downsamples.append(nn.Conv2d(ch, ch, kernel_size=3, stride=2, padding=1))
                skip_chs.append(ch)

        self.mid_1 = block(ch, ch, mid_depth)
        self.mid_2 = block(ch, ch, 0)

        self.ups = nn.ModuleList()
        self.upsamples = nn.ModuleList()
        for i in reversed(range(len(channel_mult))):
            blocks = nn.ModuleList()
            for _ in range(num_res_blocks + 1):     # un bloc de plus qu'à la descente : chacun consomme un skip
                blocks.append(block(ch + skip_chs.pop(), channel_mult[i] * model_ch, depths[i]))
                ch = channel_mult[i] * model_ch
            self.ups.append(blocks)
            if i > 0:
                self.upsamples.append(Upsample(ch))

        self.final_conv = nn.Sequential(
            nn.GroupNorm(num_groups=groups, num_channels=ch),
            nn.SiLU(),
            nn.Conv2d(ch, out_ch, kernel_size=3, padding=1)
        )
        nn.init.zeros_(self.final_conv[-1].weight)
        nn.init.zeros_(self.final_conv[-1].bias)

    def forward(self, x: torch.Tensor, t: torch.Tensor, context: torch.Tensor, vector: torch.Tensor | None = None):
        # x : (B, in_ch, H, W) | t : (B,) | context : (B, L, context_dim) | vector : (B, vector_dim)
        t_emb = self.time_mlp(t)
        if self.vector_mlp is not None:
            t_emb = t_emb + self.vector_mlp(vector)

        x = self.init_conv(x)
        skips = [x]
        for i, blocks in enumerate(self.downs):
            for block in blocks:
                x = block(x, t_emb, context)
                skips.append(x)
            if i < len(self.downsamples):
                x = self.downsamples[i](x)
                skips.append(x)

        x = self.mid_1(x, t_emb, context)
        x = self.mid_2(x, t_emb, context)

        for i, blocks in enumerate(self.ups):
            for block in blocks:
                x = block(torch.cat([x, skips.pop()], dim=1), t_emb, context)
            if i < len(self.upsamples):
                x = self.upsamples[i](x)

        return self.final_conv(x)
