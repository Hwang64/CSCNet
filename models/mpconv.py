import torch
import torch.nn as nn
import torch.nn.functional as F

class MPConv(nn.Module):
    def __init__(self, in_ch, out_ch, kernel_size=3, stride=1, padding=1):
        super().__init__()
        self.conv = nn.Conv2d(in_ch, out_ch, kernel_size, stride, padding, bias=False)
        self.mask_kernel = nn.Parameter(torch.ones(1, 1, kernel_size, kernel_size), requires_grad=False)
        self.bias = nn.Parameter(torch.zeros(out_ch))

    def forward(self, x, mask):
        with torch.no_grad():
            mask_sum = F.conv2d(mask, self.mask_kernel, stride=self.conv.stride, padding=self.conv.padding)
        
        output = self.conv(x * mask)
        mask_ratio = self.mask_kernel.numel() / (mask_sum + 1e-8)
        output = output * mask_ratio + self.bias.view(1, -1, 1, 1)
        
        new_mask = torch.ones_like(mask_sum)
        new_mask[mask_sum == 0] = 0
        return output, new_mask