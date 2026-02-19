import os
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from models.cscnet import CSCNet
from data.dataset import XRayDataset
from utils.logger import Logger
import torch.nn.functional as F

def train():
    # Configuration (Mocking cfg for standalone run)
    cfg = {
        'device': 'cuda' if torch.cuda.is_available() else 'cpu',
        'data': {'fg_path': './data/fg', 'bg_path': './data/bg', 'mask_path': './data/mask', 'batch_size': 8, 'img_size': 256},
        'model': {'lr_g': 2e-4, 'lr_d': 1e-4},
        'train': {'epochs': 200, 'checkpoint_dir': './checkpoints'}
    }
    
    device = torch.device(cfg['device'])
    os.makedirs(cfg['train']['checkpoint_dir'], exist_ok=True)
    logger = Logger('./logs')

    # Initialize CSCNet (Generator and Discriminator)
    model = CSCNet().to(device)
    dataset = XRayDataset(cfg, is_train=True)
    dataloader = DataLoader(dataset, batch_size=cfg['data']['batch_size'], shuffle=True)

    opt_G = torch.optim.Adam(model.gen.parameters(), lr=cfg['model']['lr_g'], betas=(0.5, 0.999))
    opt_D = torch.optim.Adam(model.disc.parameters(), lr=cfg['model']['lr_d'], betas=(0.5, 0.999))

    for epoch in range(cfg['train']['epochs']):
        for i, data in enumerate(dataloader):
            I_f = data['fg'].to(device)
            I_b = data['bg'].to(device)
            M = data['mask'].to(device)

            # 1. Generate Synthetic Image
            I_s = model(I_f, I_b, M)
            
            # 2. Create Fake Ground Truth for unsupervised guidance
            # Eqn. (21): I_hat = If * M + Ib_inpainted * (1-M)
            I_hat = (I_f * M + I_b * (1 - M)).detach()

            # 3. Update Discriminator
            opt_D.zero_grad()
            d_real = model.disc(I_hat)
            d_fake = model.disc(I_s.detach())
            loss_D = (torch.mean(F.relu(1. - d_real)) + torch.mean(F.relu(1. + d_fake)))
            loss_D.backward()
            opt_D.step()

            # 4. Update Generator
            opt_G.zero_grad()
            g_fake = model.disc(I_s)
            loss_G_adv = -torch.mean(g_fake)
            # Total Variation Regularization for smoothness
            loss_TV = torch.sum(torch.abs(I_s[:, :, :, :-1] - I_s[:, :, :, 1:])) + \
                      torch.sum(torch.abs(I_s[:, :, :-1, :] - I_s[:, :, 1:, :]))
            loss_G = loss_G_adv + 0.1 * loss_TV
            loss_G.backward()
            opt_G.step()

            if i % 50 == 0:
                logger.log(f"Epoch [{epoch}/{cfg['train']['epochs']}] Batch {i} Loss_G: {loss_G.item():.4f} Loss_D: {loss_D.item():.4f}")

        if epoch % 10 == 0:
            torch.save(model.gen.state_dict(), f"{cfg['train']['checkpoint_dir']}/G_epoch_{epoch}.pth")

if __name__ == "__main__":
    train()