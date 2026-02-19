import torch
import torch.nn as nn
import torch.nn.functional as F
from .encoder import Encoder
from .style_fusion import StyleFusionModule
from .blocks import UpConvBlock

class CSCGenerator(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = Encoder()
        self.sfm = StyleFusionModule()
        self.up1 = UpConvBlock(256, 128)
        self.up2 = UpConvBlock(128, 64)
        self.final = nn.Sequential(
            nn.Conv2d(64, 3, kernel_size=3, padding=1),
            nn.Tanh()
        )

    def forward(self, I_f, I_b, M):
        feat_f, f2, f1 = self.encoder(I_f, M)
        feat_b = F.interpolate(I_b, size=feat_f.shape[2:], mode='bilinear', align_corners=False)
        
        F_s = self.sfm(feat_f, feat_b)
        
        x = self.up1(F_s)
        x = self.up2(x)
        return self.final(x)