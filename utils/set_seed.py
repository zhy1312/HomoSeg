import random
import numpy as np
import torch
import os
import albumentations

def set_seed(seed=3407):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)  # cpu
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    albumentations.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)  # gpu
        torch.cuda.manual_seed_all(seed)  # all gpus
