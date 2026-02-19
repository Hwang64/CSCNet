import torch
import torch.nn as nn

class GANLoss(nn.Module):

    def __init__(self):
        super(GANLoss, self).__init__()

    def discriminator_loss(self, D, I_s, I_hat):
        """
        L_D = E[max(0, 1 - D(I_hat))] + E[max(0, 1 + D(I_s))]
        """
        real_loss = torch.mean(torch.relu(1.0 - D(I_hat)))
        fake_loss = torch.mean(torch.relu(1.0 + D(I_s)))
        return real_loss + fake_loss

    def generator_loss(self, D_fake):

        return -torch.mean(D_fake)