from pathlib import Path
import torch
from natsort import natsorted
from PIL import Image
from torchvision.transforms import RandomCrop
from torchvision.transforms import functional as TF

from utils import randfilp, randrot


class PairedImages(torch.utils.data.Dataset):
    """Match infrared and visible images by filename."""

    def __init__(self, root):
        self.ir_folder = root / 'ir'
        self.vis_folder = root / 'vi'
        extensions = {'.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff', '.webp'}

        def names(folder):
            return {p.name for p in folder.iterdir()
                    if p.is_file() and p.suffix.lower() in extensions}

        ir_names = names(self.ir_folder)
        vi_names = names(self.vis_folder)
        if ir_names != vi_names:
            example = sorted(ir_names ^ vi_names)[0]
            raise ValueError(f'Unpaired image in {root}: {example}')
        if not ir_names:
            raise ValueError(f'No image pairs found in {root}')
        self.ir_list = natsorted(ir_names)

    def __len__(self):
        return len(self.ir_list)

    def read_pair(self, index):
        name = self.ir_list[index]
        with Image.open(self.ir_folder / name) as image:
            ir = image.convert('L')
        with Image.open(self.vis_folder / name) as image:
            vi = image.convert('RGB')
        if ir.size != vi.size:
            raise ValueError(f'Image sizes do not match for {name}: {ir.size} and {vi.size}')
        return ir, vi, name


class MSRSData(PairedImages):
    """Apply the same random training transforms to both images."""

    def __init__(self, opts):
        super().__init__(Path(opts.dataroot) / 'train')
        self.crop = RandomCrop(352)

    def __getitem__(self, index):
        ir, vi, _ = self.read_pair(index)
        pair = torch.cat([TF.to_tensor(vi), TF.to_tensor(ir)], dim=0).unsqueeze(0)
        if min(pair.shape[-2:]) <= 352:
            pair = TF.resize(pair, 352)
        patch = self.crop(randrot(randfilp(pair)))
        vi, ir = torch.split(patch, [3, 1], dim=1)
        return ir.squeeze(0), vi.squeeze(0)


class FusionData(PairedImages):
    """Retain the original dimensions for saving the fused image."""

    def __init__(self, opts):
        super().__init__(Path(opts.dataroot) / opts.dataname / 'test')

    def __getitem__(self, index):
        ir, vi, name = self.read_pair(index)
        width, height = ir.size
        if min(width, height) < 32:
            raise ValueError(f'Image dimensions must be at least 32 pixels: {name}')
        size = (width - width % 32, height - height % 32)
        return TF.to_tensor(ir.resize(size)), TF.to_tensor(vi.resize(size)), name, width, height
