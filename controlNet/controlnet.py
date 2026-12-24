import torch
import torch.nn as nn
from ddpm.u_net import UNet
import copy


def make_zero_conv(channels):
    conv = nn.Conv2d(channels, channels, kernel_size = 1)
    nn.init.zeros_(conv.weight)
    nn.init.zeros_(conv.bias)
    return conv


class ControlNet(nn.Module):
    def __init__(self,
                 cnet_in_ch: int,
                 unet: UNet,
                 model_ckpt: str = None,
                 device: str = None,
                 down_sample_factor: int = 1):
        super().__init__()
        self.freezed_unet = unet

        if model_ckpt is not None:
            state = torch.load(model_ckpt, map_location = device)
            self.freezed_unet.load_state_dict(state, strict = True)

        for p in self.freezed_unet.parameters():
            p.requires_grad_(False)

        self.cnet_init_conv = copy.deepcopy(self.freezed_unet.init_conv)
        self.cnet_time_mlp = copy.deepcopy(self.freezed_unet.time_mlp)
        self.cnet_downs = copy.deepcopy(self.freezed_unet.downs)
        self.cnet_bottleneck = copy.deepcopy(self.freezed_unet.bottleneck)

        # deepcopy recopie aussi requires_grad=False : on dégèle la copie, sinon elle n'apprend jamais
        for m in (self.cnet_init_conv, self.cnet_time_mlp, self.cnet_downs, self.cnet_bottleneck):
            m.requires_grad_(True)

        # Hint encoder
        base_ch = 16
        factor = down_sample_factor
        hint_layers = [nn.Sequential(
            nn.Conv2d(cnet_in_ch, 16, kernel_size = 3, padding = 1),
            nn.SiLU()
        )]
        while factor > 1:
            hint_layers.append(nn.Sequential(
                nn.Conv2d(base_ch, base_ch*2, kernel_size=3, padding=1, stride=2),
                nn.SiLU(),
                nn.Conv2d(base_ch*2, base_ch*2, kernel_size=3,padding=1),
            ))
            base_ch*= 2
            factor//= 2

        model_ch = self.freezed_unet.init_conv.out_channels
        hint_layers.append(nn.Sequential(
            nn.Conv2d(base_ch, model_ch, kernel_size = 3, padding = 1),
            nn.SiLU(),
            make_zero_conv(model_ch)
        ))
        self.hint_encoder = nn.Sequential(*hint_layers)

        # Zero convs pour les skips des DownBlocks
        self.zero_convs_down = nn.ModuleList([
            make_zero_conv(down.downsample.in_channels)
            for down in self.freezed_unet.downs
        ])

        # Zero convs pour le bottleneck (2 points d'injection)
        bottleneck_ch = self.freezed_unet.downs[-1].downsample.in_channels
        self.zero_conv_mid_1 = make_zero_conv(bottleneck_ch)
        self.zero_conv_mid_2 = make_zero_conv(bottleneck_ch)

    def get_params(self):
        params= (
            list(self.cnet_init_conv.parameters()) +
            list(self.cnet_time_mlp.parameters()) +
            list(self.cnet_downs.parameters()) +
            list(self.cnet_bottleneck.parameters()) +
            list(self.hint_encoder.parameters()) +
            list(self.zero_convs_down.parameters()) +
            list(self.zero_conv_mid_1.parameters()) +
            list(self.zero_conv_mid_2.parameters())
        )
        return params
    

    def forward(self, x, t, hint, control_scale = 1.0):

        hint_feat = self.hint_encoder(hint)
        x_init = x

        # Copie ControlNet : descente complète
        t_emb_cnet = self.cnet_time_mlp(t)
        x_cnet = self.cnet_init_conv(x) + hint_feat

        skips_cnet = []
        for down, zc in zip(self.cnet_downs, self.zero_convs_down):
            x_cnet, skip = down(x_cnet, t_emb_cnet)
            skips_cnet.append(zc(skip))

        # Copie ControlNet : bottleneck
        x_cnet = self.cnet_bottleneck.resnet_1(x_cnet, t_emb_cnet)
        x_cnet = self.cnet_bottleneck.attn(x_cnet)
        skips_cnet_mid_1 = self.zero_conv_mid_1(x_cnet)
        x_cnet = self.cnet_bottleneck.resnet_2(x_cnet, t_emb_cnet)
        skips_cnet_mid_2 = self.zero_conv_mid_2(x_cnet)

        # UNet gelé : descente avec injection des skips cnet à chaque étage
        t_emb = self.freezed_unet.time_mlp(t)
        x = self.freezed_unet.init_conv(x_init)

        skips_unet = []
        for i, down in enumerate(self.freezed_unet.downs):
            x, skip = down(x, t_emb)
            skips_unet.append(skip + control_scale * skips_cnet[i])

        # Bottleneck avec injections
        x = self.freezed_unet.bottleneck.resnet_1(x, t_emb)
        x = self.freezed_unet.bottleneck.attn(x)
        x = x + control_scale * skips_cnet_mid_1
        x = self.freezed_unet.bottleneck.resnet_2(x, t_emb)
        x = x + control_scale * skips_cnet_mid_2

        # Decoder
        for up in self.freezed_unet.ups:
            x = up(x, skip = skips_unet.pop(), t_emb = t_emb)
        return self.freezed_unet.final_conv(x)