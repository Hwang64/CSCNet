import torch.nn as nn
from .mpconv import MPConv

class Encoder(nn.Module):
    def __init__(self, in_ch=3):
        super().__init__()
        self.layer1 = MPConv(in_ch, 64)
        self.layer2 = MPConv(64, 128, stride=2)
        self.layer3 = MPConv(128, 256, stride=2)

    def forward(self, x, mask):
        x1, m1 = self.layer1(x, mask)
        x2, m2 = self.layer2(x1, m1)
        x3, m3 = self.layer3(x2, m2)
        return x3, x2, x1