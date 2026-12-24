import torch
import torch.nn as nn
import torch.nn.functional as F
from ddpm.u_net import DownBlock, BottleneckBlock, UpBlock

class Encoder(nn.Module):
    def __init__(self, img_ch, latent_ch: int = 4, 
                 channels=[64, 128, 256, 256], 
                 has_attn=[False,False,False,False],
                 groups:int = 32,
                 dim_time:int = 256,
                 use_vqvae:bool = False
                 ):
        super().__init__()
        self.use_vqvae = use_vqvae
        self.init_conv = nn.Conv2d(in_channels=img_ch,out_channels=channels[0], kernel_size=3, padding=1)

        self.downs = nn.ModuleList ([
            DownBlock(
                in_ch=channels[i],
                out_ch=channels[i+1],
                dim_emb_time=dim_time,
                groups = groups,
                has_attention=has_attn[i],
                use_time=False
            )for i in range(len(channels)-1)
        ])
        
        self.bottleneck = BottleneckBlock(channels[-1], dim_time, groups, use_time=False)

        self.norm_out= nn.GroupNorm(num_groups=groups, num_channels=channels[-1])
        self.final_conv= nn.Conv2d(channels[-1], latent_ch if use_vqvae else 2 * latent_ch, kernel_size=3, padding=1) # latent_ch canaux pour vqvae
    
    def forward(self, x:torch.Tensor):
        x = self.init_conv(x)
        for down in self.downs:
            x, _ = down(x)
        x = self.bottleneck(x)
        x = self.norm_out(x)
        x = F.silu(x)
        x = self.final_conv(x) # [B, 2*latent_ch, H/2^N, W/2^N]
            
        if self.use_vqvae:
            return x, None, None
        else:
            mean, log_var = torch.chunk(x, 2, dim=1)
            log_var = torch.clamp(log_var, -30.0, 20.0)
            return x, mean, log_var

class Decoder(nn.Module):
    def __init__(self, img_ch, latent_ch: int = 4,
                 channels=[64, 128, 256, 256 ],
                 has_attn=[False,False,False,False],
                 groups:int = 32,
                 dim_time:int = 256):
        super().__init__()

        reverse_channels = list(reversed(channels))
        reverse_has_attn = list(reversed(has_attn))
        self.init_conv = nn.Conv2d(latent_ch, reverse_channels[0],kernel_size=3, padding=1) # z a déjà été samplé depuis N(μ, σ²), c'est un seul vecteur de latent_ch canaux

        self.bottleneck = BottleneckBlock(reverse_channels[0],dim_emb_time=dim_time,groups=groups,num_heads=4,use_time= False)

        self.ups = nn.ModuleList([
            UpBlock(
                in_ch = reverse_channels[i],
                out_ch= reverse_channels[i+1],
                dim_emb_time = dim_time,
                groups=groups,
                num_layers= 3,
                has_attention = reverse_has_attn[i],
                use_time= False,
                use_skip = False
            )
        for i in range(len(reverse_channels)-1)
        ])

        self.norm_out= nn.GroupNorm(num_groups=groups, num_channels=reverse_channels[-1])
        self.final_conv= nn.Conv2d(reverse_channels[-1], img_ch, kernel_size=3, padding=1)

    def forward(self, x:torch.Tensor):
        x = self.init_conv(x)
        x = self.bottleneck(x)
        for up in self.ups:
            x = up(x, skip= None)

        x = self.norm_out(x)
        x = F.silu(x)
        return self.final_conv(x) # [B, img_ch, H, W]

class VAE(nn.Module):
    def __init__(self, img_ch:int =3, latent_ch: int = 4, 
                 channels=[64, 128, 256, 256], 
                 has_attn=[False,False,False,False],
                 groups:int = 32,
                 dim_time:int = 256,
                 use_vqvae:bool = False):
        super().__init__()
        self.encoder = Encoder(img_ch, latent_ch, channels, has_attn,groups,dim_time, use_vqvae)
        self.decoder = Decoder(img_ch, latent_ch, channels, has_attn,groups,dim_time)
    
    def encode(self, x:torch.Tensor):
        _, mean, log_var = self.encoder(x)
        if self.training:
            std = torch.exp(0.5 * log_var)
            eps = torch.randn_like(std)
            z = mean + std * eps
        else:
            z = mean   # déterministe en inférence
        return z, mean, log_var

    def decode(self, z:torch.Tensor):
        return self.decoder(z)
        
    def forward(self,x:torch.Tensor):
        z, mu, log_var = self.encode(x)
        return self.decode(z), mu, log_var


def load_vae(cfg: dict, vae_path: str) -> VAE:
    """VAE déjà entraîné et gelé : la diffusion se fait dans son latent."""
    vae = VAE(**cfg["vae"]).to(cfg["device"])
    vae.load_state_dict(torch.load(vae_path, map_location=cfg["device"]))
    return vae.eval().requires_grad_(False)
