import os
import torch
from torch.utils.data import Dataset
from PIL import Image
import torchvision.transforms as T
from .mask_perturb import AffineTransformProvider

class XRayDataset(Dataset):

    def __init__(self, cfg, is_train=True):

        self.cfg = cfg
        self.is_train = is_train
        self.img_size = cfg['data']['img_size']
        
        self.fg_root = cfg['data']['fg_path']
        self.bg_root = cfg['data']['bg_path']
        self.mask_root = cfg['data']['mask_path']
        
        self.fg_names = sorted(os.listdir(self.fg_root))
        self.bg_names = sorted(os.listdir(self.bg_root))
        
        self.transform = T.Compose([
            T.Resize(self.img_size),
            T.ToTensor(),
            T.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
        ])
        
        self.perturb = AffineTransformProvider() if is_train else None

    def __getitem__(self, idx):

        fg_path = os.path.join(self.fg_root, self.fg_names[idx % len(self.fg_names)])
        mask_path = os.path.join(self.mask_root, self.fg_names[idx % len(self.fg_names)])
        bg_path = os.path.join(self.bg_root, self.bg_names[idx % len(self.bg_names)])

        I_f = Image.open(fg_path).convert('RGB')
        M = Image.open(mask_path).convert('L') 
        I_b = Image.open(bg_path).convert('RGB')

        
        I_f = self.transform(I_f)
        I_b = self.transform(I_b)
        M = T.ToTensor()(T.Resize(self.img_size)(M)) 

        
        if self.is_train:
            I_f, M = self.perturb.apply(I_f, M)

        return {
            'fg': I_f,   # 前景图像 If
            'bg': I_b,   # 背景图像 Ib
            'mask': M    # 分割掩码 M
        }

    def __len__(self):
        return max(len(self.fg_names), len(self.bg_names))