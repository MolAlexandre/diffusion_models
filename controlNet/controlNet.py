import torch
import torch.nn as nn
from ddpm.u_net import UNet
import copy


def make_zero_conv(channels):
    conv = nn.Conv2d(channels, channels, kernel_size=1)
    nn.init.zeros_(conv.weight)
    nn.init.zeros_(conv.bias)
    return conv


class ControlNet(nn.Module):
    def __init__(self,
                 cnet_in_ch: int,
                 unet: UNet,
                 model_locked: bool=True,
                 model_ckpt: str=None,
                 device: str=None,
                 down_sample_factor: int=1):
        super().__init__()
        self.model_locked=model_locked
        self.trained_unet=unet

        if model_ckpt is not None:
            state=torch.load(model_ckpt, map_location=device)
            self.trained_unet.load_state_dict(state, strict=True)

        for p in self.trained_unet.parameters():
            p.requires_grad_(False)

        self.cnet_init_conv=copy.deepcopy(self.trained_unet.init_conv)
        self.cnet_time_mlp=copy.deepcopy(self.trained_unet.time_mlp)
        self.cnet_downs=copy.deepcopy(self.trained_unet.downs)
        self.cnet_bottleneck=copy.deepcopy(self.trained_unet.bottleneck)

        # Hint encoder
        base_ch=16
        factor=down_sample_factor
        hint_layers=[nn.Sequential(
            nn.Conv2d(cnet_in_ch, 16, kernel_size=3, padding=1),
            nn.SiLU()
        )]
        while factor > 1:
            hint_layers.append(nn.Sequential(
                nn.Conv2d(base_ch, base_ch*2, kernel_size=3, padding=1, stride=2),
                nn.SiLU(),
                nn.Conv2d(base_ch*2, base_ch*2, kernel_size=3, padding=1),
            ))
            base_ch*=2
            factor//=2

        model_ch=self.trained_unet.init_conv.out_channels
        hint_layers.append(nn.Sequential(
            nn.Conv2d(base_ch, model_ch, kernel_size=3, padding=1),
            nn.SiLU(),
            make_zero_conv(model_ch)
        ))
        self.hint_encoder=nn.Sequential(*hint_layers)

        # Zero convs pour les skips des DownBlocks
        self.zero_convs_down=nn.ModuleList([
            make_zero_conv(down.down.in_channels)
            for down in self.trained_unet.downs
        ])

        # Zero convs pour le bottleneck (2 points d'injection)
        bot_ch=self.trained_unet.downs[-1].down.in_channels
        self.zero_conv_mid_1=make_zero_conv(bot_ch)
        self.zero_conv_mid_2=make_zero_conv(bot_ch)

    def get_params(self):
        params=(
            list(self.cnet_init_conv.parameters()) +
            list(self.cnet_time_mlp.parameters()) +
            list(self.cnet_downs.parameters()) +
            list(self.cnet_bottleneck.parameters()) +
            list(self.hint_encoder.parameters()) +
            list(self.zero_convs_down.parameters()) +
            list(self.zero_conv_mid_1.parameters()) +
            list(self.zero_conv_mid_2.parameters())
        )
        if not self.model_locked:
            params+=(
                list(self.trained_unet.ups.parameters()) +
                list(self.trained_unet.final_conv.parameters())
            )
        return params

    def forward(self, x, t, hint, control_scale=1.0):
        hint_feat=self.hint_encoder(hint)

        with torch.no_grad():
            t_emb=self.trained_unet.time_mlp(t)
            x_orig=self.trained_unet.init_conv(x)
            orig_skips=[]
            for down in self.trained_unet.downs:
                x_orig, skip=down(x_orig, t_emb)
                orig_skips.append(skip)

        t_emb_ctrl=self.cnet_time_mlp(t)
        x_ctrl=self.cnet_init_conv(x)
        x_ctrl=x_ctrl+hint_feat
        ctrl_skips=[]
        for down, zc in zip(self.cnet_downs, self.zero_convs_down):
            x_ctrl, skip=down(x_ctrl, t_emb_ctrl)
            ctrl_skips.append(zc(skip))

        x_ctrl=self.cnet_bottleneck.resnet_1(x_ctrl, t_emb_ctrl)
        x_ctrl=self.cnet_bottleneck.attn(x_ctrl)
        contrib_1=self.zero_conv_mid_1(x_ctrl)
        with torch.no_grad():
            x_orig=self.trained_unet.bottleneck.resnet_1(x_orig, t_emb)
            x_orig=self.trained_unet.bottleneck.attn(x_orig)
            x_orig=x_orig+control_scale*contrib_1.detach()

        x_ctrl=self.cnet_bottleneck.resnet_2(x_ctrl, t_emb_ctrl)
        contrib_2=self.zero_conv_mid_2(x_ctrl)
        with torch.no_grad():
            x_orig=self.trained_unet.bottleneck.resnet_2(x_orig, t_emb)
            x_orig=x_orig+control_scale*contrib_2.detach()

        with torch.no_grad():
            for up in self.trained_unet.ups:
                s_orig=orig_skips.pop()
                s_ctrl=ctrl_skips.pop()
                x_orig=up(x_orig, skip=s_orig+control_scale*s_ctrl.detach(), t_emb=t_emb)
            return self.trained_unet.final_conv(x_orig)