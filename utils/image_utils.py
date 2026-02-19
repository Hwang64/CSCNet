import torch
import torchvision.utils as vutils

def save_image_batch(images, path, nrow=4):
    # Rescale from [-1, 1] to [0, 1]
    images = (images + 1) / 2.0
    vutils.save_image(images, path, nrow=nrow)

def denormalize(tensor):
    return tensor * 0.5 + 0.5