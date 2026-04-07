import torch
import torch.nn as nn
from ddpm.u_net import SinusoidalPosEmb, DownBlock, BottleneckBlock, UpBlock

class ClassEmbedding(nn.Module):
    def __init__(self, num_classes:int , dim_emb_time:int):
        super().__init__()
        self.embed = nn.Sequential(
            nn.Embedding(num_classes, dim_emb_time),
            nn.SiLU(),
            nn.Linear(dim_emb_time, dim_emb_time)
        )
    
    def forward(self, class_label: torch.Tensor):
        return self.embed(class_label) # (B, dim_emb_time)

class UNetConditional(nn.Module):
    def __init__(
            self, in_ch, out_ch, 
            dim_time = 256, groups = 8,
            channels=[64, 128, 256],
            has_attn=[False, False, False],
            use_skip_connections: bool = True,
            use_time_embedding: bool = True,
            num_classes: int = None,
            img_cond: bool = False,
            img_cond_input_ch: int = 1, # K : canaux filtre en entrée
            img_cond_output_ch: int = 4, # N : canaux après projection 1×1
            ):
        super().__init__()

        self.use_skip = use_skip_connections
        self.use_time = use_time_embedding
        self.img_cond = img_cond

        self.time_mlp = nn.Sequential(
            SinusoidalPosEmb(dim_time),
            nn.Linear(dim_time, dim_time * 4),
            nn.SiLU(),
            nn.Linear(dim_time * 4, dim_time)
        )

        self.class_emb = ClassEmbedding(num_classes, dim_emb_time = dim_time) if num_classes is not None else None

        if self.img_cond:
            # projeter les K canaux du filtre vers N canaux
            self.img_conv_in = nn.Conv2d(img_cond_input_ch, img_cond_output_ch, kernel_size=1, bias=False)
            self.init_conv_concat = nn.Conv2d(in_ch+img_cond_output_ch, channels[0], kernel_size=3, padding=1)
        else :
            self.init_conv = nn.Conv2d(in_ch, channels[0], kernel_size=3, padding=1, stride=1)

        self.downs = nn.ModuleList([
            DownBlock(
                in_ch=channels[i],
                out_ch=channels[i + 1],
                dim_emb_time=dim_time,
                groups=groups,
                has_attention=has_attn[i],
                use_time=use_time_embedding
            )
            for i in range(len(channels) - 1)
        ])

        self.bottleneck = BottleneckBlock(channels[-1], dim_time, groups, use_time=use_time_embedding)

        reversed_channels = list(reversed(channels))
        reversed_has_attn = list(reversed(has_attn))
        self.ups = nn.ModuleList([
            UpBlock(
                in_ch=reversed_channels[i],
                out_ch=reversed_channels[i + 1],
                dim_emb_time=dim_time,
                groups=groups,
                has_attention=reversed_has_attn[i],
                use_time=use_time_embedding,
                use_skip=use_skip_connections
            )
            for i in range(len(reversed_channels) - 1)
        ])

        self.final_conv = nn.Sequential(
            nn.GroupNorm(num_groups=groups, num_channels=channels[0]),
            nn.SiLU(),
            nn.Conv2d(channels[0], out_ch, kernel_size=3, padding=1, stride=1)
        )

    def forward(self, 
                x: torch.Tensor,
                t:torch.Tensor | None = None,
                class_label: torch.Tensor | None = None,
                context_mask: torch.Tensor | None = None,
                image_cond: torch.Tensor | None = None,
                ):
        if self.use_time:
            t_emb = self.time_mlp(t)
            if self.class_emb is not None and class_label is not None:
                class_emb = self.class_emb(class_label)
                # context_mask = 1 unconditional, 0: conditional
                if context_mask is not None:
                    class_emb = class_emb * (1 - context_mask[:, None].float())
                t_emb = t_emb + class_emb
        else : 
            t_emb = None

        if self.img_cond:
            crtl = self.img_conv_in(image_cond) # (B, K, H, W) → (B, N, H, W)
            x = torch.cat([crtl, x], dim=1) # (B, C+N, H, W)
            x = self.init_conv_concat(x) # (B, channels[0], H, W)
        else : 
            x = self.init_conv(x)

        skips=[]
        for down in self.downs:
            x, skip = down(x, t_emb)
            skips.append(skip)

        x = self.bottleneck(x, t_emb)

        for up in self.ups:
            # On passe skip seulement si use_skip=True
            skip = skips.pop() if self.use_skip else None # ajout dernier skip par lifo
            x = up(x, skip=skip, t_emb=t_emb)
        
        return self.final_conv(x)
