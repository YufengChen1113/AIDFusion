# AIDFusion

Official PyTorch implementation of **Revisiting Network Inertia: Dynamic Inertia Inhibition Coupled Multidimensional Periodicity for Infrared and Visible Image Fusion** (AAAI 2026).

![AIDFusion architecture](picture/Framework.png)

AIDFusion combines infrared and visible images into a single color image. The network uses a multi-dimensional modulation fusion module (MMFM) to combine features across scales and Fourier analysis convolution (FAConv) to reconstruct image details. During training, the dynamic inertia inhibition learning strategy (DIILS) progressively introduces supervision at multiple scales.

## Environment

- Ubuntu 20.04, Python 3.10.14, CUDA 12.1
- PyTorch 2.3.1 and torchvision 0.18.1

Install the remaining dependencies after setting up PyTorch and torchvision.

```bash
python -m pip install numpy Pillow natsort timm kornia tqdm
```

## Inference

Place infrared images in `datasets/MSRS/test/ir/` and visible images in `datasets/MSRS/test/vi/`. Use matching filenames and image dimensions for each pair.

```text
datasets/MSRS/test/
├── ir/
│   └── 00004N.png
└── vi/
    └── 00004N.png
```

Run from the repository root.

```bash
python test.py
```

The script loads `checkpoints/model.pth` automatically and saves fused images to `outputs/MSRS/` using the original filenames.

## Training

Place paired infrared and visible images in `datasets/MSRS/train/ir/` and `datasets/MSRS/train/vi/`. Training uses only these two directories.

```bash
python train.py
```

The default configuration trains for 100 epochs with a batch size of 12 and random 352 × 352 crops. Training logs are written to `logs/` and checkpoints to `results/`.
