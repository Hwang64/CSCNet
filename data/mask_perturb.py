import torch
import torch.nn.functional as F
import numpy as np

class AffineTransformProvider:

    def __init__(self, rotation_range=30, scale_range=(0.5, 1.2), translate_range=0.2):
        self.rotation_range = rotation_range
        self.scale_range = scale_range
        self.translate_range = translate_range

    def apply(self, I_f, M):

        angle = np.random.uniform(-self.rotation_range, self.rotation_range)
        scale = np.random.uniform(self.scale_range[0], self.scale_range[1])
        tx = np.random.uniform(-self.translate_range, self.translate_range)
        ty = np.random.uniform(-self.translate_range, self.translate_range)

        theta = self._get_affine_matrix(angle, scale, tx, ty)
        
        I_f = I_f.unsqueeze(0)
        M = M.unsqueeze(0)
        
        grid = F.affine_grid(theta, I_f.size(), align_corners=False)
        I_f_transformed = F.grid_sample(I_f, grid, align_corners=False)
        M_transformed = F.grid_sample(M, grid, align_corners=False)

        return I_f_transformed.squeeze(0), M_transformed.squeeze(0)

    def _get_affine_matrix(self, angle, scale, tx, ty):

        angle_rad = np.deg2rad(angle)

        matrix = torch.tensor([[
            [scale * np.cos(angle_rad), -scale * np.sin(angle_rad), tx],
            [scale * np.sin(angle_rad),  scale * np.cos(angle_rad), ty]
        ]], dtype=torch.float32)
        return matrix