import os

import numpy as np
from PIL import Image
import torch


def tensor2img(img):
    img = img.cpu().float().numpy()
    if img.shape[0] == 1:
        img = np.tile(img, (3, 1, 1))
    img = np.transpose(img, (1, 2, 0)) * 255.0
    return img.astype(np.uint8)


def save_img_single(img, name, width=None, height=None):
    img = tensor2img(img)
    img = Image.fromarray(img)
    if width is not None and height is not None:
        img = img.resize((int(width), int(height)))
    img.save(name)


def load_model(model, path, device):
    checkpoint = torch.load(path, map_location=device)
    model.load_state_dict(checkpoint['MTAN'], strict=True)
    return model


class Saver:
    def __init__(self, opts):
        self.model_dir = os.path.join(opts.result_dir, opts.name, 'checkpoints')
        os.makedirs(self.model_dir, exist_ok=True)

    def write_model(self, ep, total_it, model, optimizer, device):
        path = os.path.join(self.model_dir, f'{ep:05d}.pth')
        state = {
            'MTAN': model.cpu().state_dict(),
            'optimizer': optimizer.state_dict(),
            'ep': ep,
            'total_it': total_it,
        }
        torch.save(state, path)
        model.to(device)
