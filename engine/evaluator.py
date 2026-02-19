import torch
import numpy as np
from utils.metrics import calculate_fid, calculate_psnr, calculate_ssim

class Evaluator:
    def __init__(self, generator, test_dataset, cfg):
        self.G = generator.to(cfg['device'])
        self.test_loader = DataLoader(test_dataset, batch_size=1)
        self.device = cfg['device']

    @torch.no_grad()
    def evaluate(self):
        self.G.eval()
        psnr_list, ssim_list = [], []
        
        real_features = []
        fake_features = []
        
        for data in self.test_loader:
            I_f = data['fg'].to(self.device)
            I_b = data['bg'].to(self.device)
            M = data['mask'].to(self.device)
            
            I_s = self.G(I_f, I_b, M)
            
            I_hat = I_f * M + I_b * (1 - M)
            
            psnr = calculate_psnr(I_s, I_hat)
            ssim = calculate_ssim(I_s, I_hat)
            
            psnr_list.append(psnr)
            ssim_list.append(ssim)
            
        avg_psnr = np.mean(psnr_list)
        avg_ssim = np.mean(ssim_list)
        
        print(f"Evaluation Results: PSNR: {avg_psnr:.2f}, SSIM: {avg_ssim:.4f}")
        return {"psnr": avg_psnr, "ssim": avg_ssim}

    def visualize_results(self, save_path):
        self.G.eval()
        pass