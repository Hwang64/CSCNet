import torch

class Config:

    DATA_ROOT = "./data"
    FG_DIR = "foregrounds"
    BG_DIR = "backgrounds"
    MASK_DIR = "masks"
    CHECKPOINT_DIR = "./checkpoints"
    

    BATCH_SIZE = 8  
    NUM_EPOCHS = 200
    LR_G = 2e-4
    LR_D = 2e-4
    IMAGE_SIZE = (256, 256)
   
    FEATURE_CHANNELS = 256      
    
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"