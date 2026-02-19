import torch
import torch.nn as nn
from torchvision import models

class PerceptualLoss(nn.Module):

    def __init__(self):
        super(PerceptualLoss, self).__init__()
        vgg = models.vgg19(pretrained=True).features
        self.slice1 = nn.Sequential(*list(vgg.children())[:4]) # Conv1_2
        self.slice2 = nn.Sequential(*list(vgg.children())[4:9]) # Conv2_2
        for param in self.parameters():
            param.requires_grad = False

    def forward(self, I_s, I_hat):
        feat_s = self.slice1(I_s)
        feat_hat = self.slice1(I_hat)
        loss = torch.mean((feat_s - feat_hat) ** 2)
        return loss