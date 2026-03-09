import torch
import torch.nn as nn
import math

class SinusoidalPosEmb(nn.Module):
    def __init__(self, dim_emb_time:int):
        super().__init__()
        self.dim_emb_time = dim_emb_time
    
    def forward(self, t: torch.Tensor):
        device=t.device # Pour un nouveau tenseur on doit indiquer dans quel cpu il se trouve
        half = self.dim_emb_time // 2
        freqs = torch.exp(- math.log(10000) * torch.arange(start =0,end = half, device = device) / (half - 1))
        args = torch.outer(t.float(), freqs) # produit extérieur de deux vecteurs 1D → matrice 2D (B, half)
        return torch.cat([args.sin(), args.cos()], dim=-1) #(B, dim_emb_time) on encode une image (B) sur les dimensions(dim_emb_time)

class ResNetBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, dim_emb_time: int, groups: int = 8):
        super().__init__()

        self.resnet_1 = nn.Sequential(
            nn.GroupNorm(num_groups=groups, num_channels=in_ch),
            nn.SiLU(),
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, stride=1)  # (B, out_ch, H, W)
        )

        self.time_embedding = nn.Sequential(
            nn.SiLU(),
            nn.Linear(dim_emb_time, out_ch)
        )

        self.resnet_2 = nn.Sequential(
            nn.GroupNorm(num_groups=groups, num_channels=out_ch),  # out_ch car apres resnet_1 on a out_ch canaux
            nn.SiLU(),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, stride=1)
        )

        # si in_ch != out_ch on ne peut pas faire y + x directement, les shapes sont differentes
        self.residual = nn.Conv2d(in_ch, out_ch, kernel_size=1) if in_ch != out_ch else nn.Identity()

    def forward(self, x: torch.Tensor, t_emb: torch.Tensor):
        y = x
        y = self.resnet_1(y)
        y = y + self.time_embedding(t_emb)[:, :, None, None] # injection du time embedding : (B, out_ch) -> (B, out_ch, 1, 1) pour broadcaster sur (B, out_ch, H, W)
        y = self.resnet_2(y)
        return y + self.residual(x)

class AttentionBlock(nn.Module):
    def __init__(self, channels: int, num_heads: int = 4, groups: int = 8):
        super().__init__()
        self.norm = nn.GroupNorm(num_groups=groups, num_channels=channels)
        self.attention = nn.MultiheadAttention(embed_dim=channels, num_heads=num_heads, batch_first=True)

    def forward(self, x: torch.Tensor):
        B, C, H, W = x.shape
        h = self.norm(x)
        h = h.reshape(B, C, H * W).permute(0, 2, 1) # (B, C, H, W) -> (B, H*W, C) : reshape image en sequence pour l'attention (B, seq_len, embed_dim)
        h, _ = self.attention(h, h, h) # self-attention : query = key = value
        h = h.permute(0, 2, 1).reshape(B, C, H, W) # (B, H*W, C) -> (B, C, H, W) : retour en image
        return x + h # connexion residuelle

class DownBlock(nn.Module):
    def __init__(self,in_ch: int,out_ch: int, dim_emb_time: int,groups: int = 8,num_heads: int = 4,has_attention: bool = False):
        super().__init__()

        self.resnet = ResNetBlock(in_ch, out_ch, dim_emb_time, groups) # "augmente le nombre de feature qu'on regarde"
        self.attn = AttentionBlock(out_ch, num_heads=num_heads, groups=groups) if has_attention else nn.Identity()
        self.downsample = nn.Conv2d(out_ch, out_ch, kernel_size=4, stride=2, padding=1) # Downsample : réduction de la résolution H, W -> H/2, W/2

    def forward(self, x: torch.Tensor, t_emb: torch.Tensor):

        x = self.resnet(x, t_emb) # (B, out_ch, H, W)
        x = self.attn(x) # (B, out_ch, H, W)
        skip = x 
        x = self.downsample(x) # Downsample (B, out_ch, H/2, W/2)

        return x, skip

class BottleneckBlock(nn.Module):
    def __init__(self, channel: int, dim_emb_time: int,groups: int = 8,num_heads: int = 4):
        super().__init__()
        self.resnet_1 = ResNetBlock(channel, channel, dim_emb_time, groups)
        self.attn = AttentionBlock(channel, num_heads=num_heads, groups=groups)
        self.resnet_2 = ResNetBlock(channel, channel, dim_emb_time, groups)

    def forward(self, x:torch.Tensor, t_emb: torch.Tensor):
        x = self.resnet_1(x, t_emb)
        x = self.attn(x)
        x = self.resnet_2(x, t_emb)
        return x

class UpBlock(nn.Module):
    def __init__(self,in_ch: int,out_ch: int, dim_emb_time: int, groups: int = 8,num_heads: int = 4, has_attention: bool = False ):
        super().__init__()
        self.upsample =nn.ConvTranspose2d(in_ch, in_ch, kernel_size=4, stride=2, padding=1) # up : augmentation de la résolution H, W -> 2*H, 2*W
        self.resnet = ResNetBlock(in_ch *2 , out_ch, dim_emb_time, groups) # on suppose skip_ch meme taille
        self.attn = AttentionBlock(out_ch, num_heads=num_heads, groups=groups) if has_attention else nn.Identity()

    def forward(self, x: torch.Tensor, skip:torch.Tensor, t_emb: torch.Tensor):
        x = self.upsample(x) # Upsample (B, in_ch, 2*H/2, 2*W/2)
        x = torch.cat([x,skip], dim=1)

        x = self.resnet(x, t_emb) # (B, in_ch, H, W)
        x = self.attn(x) # (B, in_ch, H, W)      

        return x
        
class UNet(nn.Module):
    def __init__(self, in_ch, out_ch, dim_time = 256, groups = 8,
                 channels=[64, 128, 256, 512],
                 has_attn=[False, True, True, True]):
        super().__init__()

        self.time_mlp =nn.Sequential(
            SinusoidalPosEmb(dim_time),
            nn.Linear(dim_time,dim_time*4),
            nn.SiLU(),
            nn.Linear(dim_time*4,dim_time)
        )

        self.init_conv = nn.Conv2d(in_channels=in_ch, out_channels=channels[0], kernel_size=3, padding=1, stride=1)
        self.downs = nn.ModuleList([])
        for i in range(len(channels)-1):
            self.downs.append(DownBlock(
                in_ch=channels[i],
                out_ch=channels[i+1],
                dim_emb_time=dim_time,
                has_attention=has_attn[i]
            ))

        self.bottleneck = BottleneckBlock(channels[-1], dim_time, groups)

        self.ups = nn.ModuleList([])
        reversed_channels = list(reversed(channels)) # ex: [512, 256, 128, 64]
        reversed_has_attn = list(reversed(has_attn))
        for i in range(len(reversed_channels)-1):
            self.ups.append(UpBlock(
                in_ch=reversed_channels[i],
                out_ch=reversed_channels[i+1],
                dim_emb_time=dim_time,
                has_attention=reversed_has_attn[i]
            ))
        
        self.final_conv = nn.Sequential(
            nn.GroupNorm(num_groups=groups, num_channels=channels[0]),
            nn.SiLU(),
            nn.Conv2d(in_channels=channels[0],out_channels=out_ch, kernel_size=3, padding=1, stride=1)
        )
    def forward(self, x:torch.Tensor, t:torch.Tensor):
        t_emb = self.time_mlp(t) 
        x = self.init_conv(x)

        skips=[]
        for down in self.downs:
            x, skip = down(x, t_emb)
            skips.append(skip)

        x = self.bottleneck(x, t_emb)

        for up in self.ups:
            x = up(x, skips.pop(), t_emb) # ajout dernier skip par lifo

        return self.final_conv(x)




