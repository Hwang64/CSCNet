import torch
import torch.optim as optim
from torch.utils.data import DataLoader
from losses.gan import GANLoss
from losses.style import TVLoss

class Trainer:
    def __init__(self, generator, discriminator, train_dataset, cfg):
        self.cfg = cfg
        self.device = torch.device(cfg['device'])
        
        self.G = generator.to(self.device)
        self.D = discriminator.to(self.device)
        
        self.train_loader = DataLoader(
            train_dataset, 
            batch_size=cfg['data']['batch_size'], 
            shuffle=True
        )
        
        self.opt_G = optim.Adam(self.G.parameters(), lr=cfg['model']['lr_g'], betas=(0.5, 0.999))
        self.opt_D = optim.Adam(self.D.parameters(), lr=cfg['model']['lr_d'], betas=(0.5, 0.999))
        
        self.gan_loss = GANLoss()
        self.tv_loss = TVLoss(weight=0.1)

    def get_fake_ground_truth(self, I_f, I_b, M):

        I_hat = I_f * M + I_b * (1 - M)
        return I_hat.detach()

    def train_epoch(self, epoch):
        self.G.train()
        self.D.train()
        
        for i, data in enumerate(self.train_loader):
            I_f = data['fg'].to(self.device)
            I_b = data['bg'].to(self.device)
            M = data['mask'].to(self.device)
            
            I_s = self.G(I_f, I_b, M)
            I_hat = self.get_fake_ground_truth(I_f, I_b, M)
           
            self.opt_D.zero_grad()
            loss_D = self.gan_loss.discriminator_loss(self.D, I_s.detach(), I_hat)
            loss_D.backward()
            self.opt_D.step()
            
            self.opt_G.zero_grad()
            loss_G_adv = self.gan_loss.generator_loss(self.D(I_s))
            loss_G_tv = self.tv_loss(I_s)
            loss_G = loss_G_adv + loss_G_tv
            
            loss_G.backward()
            self.opt_G.step()
            
            if i % 10 == 0:
                print(f"Epoch [{epoch}] Batch [{i}] Loss_G: {loss_G.item():.4f} Loss_D: {loss_D.item():.4f}")

    def save_checkpoints(self, epoch):
        torch.save(self.G.state_(), f"{self.cfg['train']['checkpoint_dir']}/G_epoch_{epoch}.pth")