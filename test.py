import os

import torch
from tqdm import tqdm

from AIDFusion import AIDFusion
from create_dataset import FusionData
from options import TestOptions
from saver import load_model, save_img_single
from utils import RGB2YCrCb, YCbCr2RGB


def main():
    # parse options
    parser = TestOptions()
    opts = parser.parse()
    # Load the fusion model.
    device = torch.device("cuda:{}".format(opts.gpu) if torch.cuda.is_available() else "cpu")
    model = AIDFusion(opts.class_nb).to(device)
    model = load_model(model, opts.resume, device)

    # define dataset
    test_dataset = FusionData(opts)
    test_loader = torch.utils.data.DataLoader(
        dataset=test_dataset,
        batch_size=opts.batch_size,
        shuffle=False)

    multi_task_tester(test_loader, model, device, opts)


def multi_task_tester(test_loader, multi_task_model, device, opts):
    multi_task_model.eval()
    test_bar = tqdm(test_loader)
    Fusion_save_dir = os.path.join(opts.result_dir, opts.dataname)
    os.makedirs(Fusion_save_dir, exist_ok=True)
    with torch.no_grad():
        for img_ir, img_vi, img_names, widths, heights in test_bar:
            img_ir = img_ir.to(device)
            img_vi = img_vi.to(device)
            _, vi_Cb, vi_Cr = RGB2YCrCb(img_vi)
            fused_img = multi_task_model(img_vi, img_ir)[0]
            fused_img = YCbCr2RGB(fused_img, vi_Cb, vi_Cr)
            for i in range(len(img_names)):
                img_name = img_names[i]
                fusion_save_name = os.path.join(Fusion_save_dir, img_name)
                save_img_single(fused_img[i, ::], fusion_save_name, widths[i], heights[i])
                test_bar.set_description('Image: {} '.format(img_name))


if __name__ == '__main__':
    main()
