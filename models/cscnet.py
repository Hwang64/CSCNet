import torch.nn as nn
from .generator import CSCGenerator
from .discriminator import Discriminator

class CSCNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.gen = CSCGenerator()
        self.disc = Discriminator()

    def forward(self, I_f, I_b, M):
        return self.gen(I_f, I_b, M)