import torch
import torch.distributed as dist

def init_distributed_mode(cfg):
    if 'rank' not in cfg:
        return
    
    torch.cuda.set_device(cfg['local_rank'])
    dist.init_process_group(
        backend='nccl',
        init_method='env://',
        world_size=cfg['world_size'],
        rank=cfg['rank']
    )

def is_main_process():
    if not dist.is_available() or not dist.is_initialized():
        return True
    return dist.get_rank() == 0