import torch
import torch.nn as nn
from torchvision.models import vgg16, VGG16_Weights

class ScalingLayer(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer('shift',torch.tensor([-0.030, -0.088, -0.188])[None,:,None,None])
        self.register_buffer('scale',torch.tensor([ 0.458,  0.448,  0.450])[None,:,None,None])
    
    def forward(self, x:torch.Tensor):
        return (x - self.shift)/self.scale

class NetLinLayer(nn.Module):
    def __init__(self, in_ch:int, use_dropout:bool = True):
        super().__init__()
        self.layer = nn.Sequential(
            nn.Dropout(0.5, inplace= use_dropout),
            nn.Conv2d(in_ch, 1 , kernel_size=1, stride=1, padding=0, bias=False)
        )
    def forward(self,x):
        x = self.layer(x)
        return x

class VGG16(nn.Module):
    def __init__(self):
        super().__init__()
        vgg = vgg16(weights=VGG16_Weights.DEFAULT)


        # Découper features en 5 slices
        self.slice1 = nn.Sequential(*list(vgg.features.children())[0:4])
        self.slice2 = nn.Sequential(*list(vgg.features.children())[4:9])
        self.slice3 = nn.Sequential(*list(vgg.features.children())[9:16])
        self.slice4 = nn.Sequential(*list(vgg.features.children())[16:23])
        self.slice5 = nn.Sequential(*list(vgg.features.children())[23:30])

        # Geler tous les paramètres (VGG ne s'entraîne pas)
        for param in self.parameters():
            param.requires_grad = False

    def forward(self, x):
        # Passer x dans chaque slice et garder chaque sortie intermédiaire
        h1 = self.slice1(x)
        h2 = self.slice2(h1)
        h3 = self.slice3(h2)
        h4 = self.slice4(h3)
        h5 = self.slice5(h4)
        
        return [h1, h2, h3, h4, h5]


def normalize_tensor(x, eps=1e-10):
    norm = torch.sqrt(torch.sum(x**2, dim=1, keepdim=True))
    return x / (norm + eps)

class LPIPS(nn.Module):
    def __init__(self):
        super().__init__()
        self.scaling_layer = ScalingLayer()
        self.net = VGG16()

        self.lin0 = NetLinLayer(64)
        self.lin1 = NetLinLayer(128)
        self.lin2 = NetLinLayer(256)
        self.lin3 = NetLinLayer(512)
        self.lin4 = NetLinLayer(512)
    
    def forward(self, input, target):

        # Convertir grayscale en RGB (MNIST)
        if input.shape[1] == 1:
            input = input.repeat(1, 3, 1, 1)
            target = target.repeat(1, 3, 1, 1)
        # normalisation ImageNet
        in0 = self.scaling_layer(input)
        in1 = self.scaling_layer(target)

        # features VGG
        feats0 = self.net(in0)
        feats1 = self.net(in1)

        # normalisation L2 + différence²
        diff0 = (normalize_tensor(feats0[0]) - normalize_tensor(feats1[0])) ** 2
        diff1 = (normalize_tensor(feats0[1]) - normalize_tensor(feats1[1])) ** 2
        diff2 = (normalize_tensor(feats0[2]) - normalize_tensor(feats1[2])) ** 2
        diff3 = (normalize_tensor(feats0[3]) - normalize_tensor(feats1[3])) ** 2
        diff4 = (normalize_tensor(feats0[4]) - normalize_tensor(feats1[4])) ** 2

        # pondération apprise + moyenne spatiale + somme
        res = (self.lin0(diff0).mean([2, 3]) +
               self.lin1(diff1).mean([2, 3]) +
               self.lin2(diff2).mean([2, 3]) +
               self.lin3(diff3).mean([2, 3]) +
               self.lin4(diff4).mean([2, 3]))

        return res
