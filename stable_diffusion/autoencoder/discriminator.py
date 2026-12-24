import torch
import torch.nn as nn


class PatchGANDiscriminator(nn.Module):
    def __init__(self, img_ch:int = 3,
                 channels:list = [64, 128, 256, 512],
                 kernels:list = [4, 4, 4, 4],
                 strides:list = [2, 2, 2, 1],
                 paddings:list = [1, 1, 1, 1]):
        super().__init__()
        self.img_ch = img_ch
        self.first_layer = nn.Sequential(
            nn.Conv2d(img_ch,channels[0],kernels[0],stride=strides[0],padding=paddings[0], bias=True),
            nn.Identity(),
            nn.LeakyReLU(0.2)
        )
        self.layers = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(channels[i],channels[i+1],kernels[i+1],stride=strides[i+1],padding=paddings[i+1], bias= False),
                nn.BatchNorm2d(channels[i+1]),
                nn.LeakyReLU(0.2)
            )
        for i in range(0, len(channels)- 1)
        ])

        self.last_layer = nn.Sequential(
            nn.Conv2d(channels[-1], out_channels=1,kernel_size=4,stride=1,padding=1, bias=True), # logits bruts
        )
        self._init_weights()    # une fois les couches créées

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.normal_(m.weight, 0.0, 0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
    
    def forward(self, x:torch.Tensor):
        x = self.first_layer(x)
        for layer in self.layers:
            x = layer(x)
        x = self.last_layer(x)
        return x

