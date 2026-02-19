import torch
import torch.nn as nn

class StyleFusionModule(nn.Module):
    def __init__(self):
        super().__init__()

    def _get_gram(self, x):
        b, c, h, w = x.size()
        feat = x.view(b, c, h * w)
        return torch.bmm(feat, feat.transpose(1, 2))

    def forward(self, F_f, F_b):
        G_f = self._get_gram(F_f)
        G_b = self._get_gram(F_b)

        mu_f, std_f = G_f.mean(dim=-1, keepdim=True), G_f.std(dim=-1, keepdim=True)
        mu_b, std_b = G_b.mean(dim=-1, keepdim=True), G_b.std(dim=-1, keepdim=True)

        F_f_norm = std_b.unsqueeze(-1) * ((F_f - mu_f.unsqueeze(-1)) / (std_f.unsqueeze(-1) + 1e-8)) + mu_b.unsqueeze(-1)

        G_delta = torch.abs(G_f - G_b)
        U, S, V = torch.svd(G_delta)
        omega = S.view(S.size(0), S.size(1), 1, 1)

        F_s = torch.exp(omega * F_f_norm + F_b)
        return F_s