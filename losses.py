# -*- coding: utf-8 -*-
import torch
import numpy as np
import torch.nn.functional as F
import math
import torch.nn as nn
import torchvision
import kornia.filters as KF

# from loss_ssim import ssim
shape = (256, 256)

import torch
import torch.nn.functional as F
from torch.autograd import Variable
import numpy as np
from math import exp
from Fusion_losses import *

"""
# ============================================
# SSIM loss
# https://github.com/Po-Hsun-Su/pytorch-ssim
# ============================================
"""


def gaussian(window_size, sigma):
    gauss = torch.Tensor([exp(-(x - window_size // 2) ** 2 / float(2 * sigma ** 2)) for x in range(window_size)])
    return gauss / gauss.sum()


def create_window(window_size, channel):
    _1D_window = gaussian(window_size, 1.5).unsqueeze(1)
    _2D_window = _1D_window.mm(_1D_window.t()).float().unsqueeze(0).unsqueeze(0)
    window = Variable(_2D_window.expand(channel, 1, window_size, window_size).contiguous())
    return window


def _ssim(img1, img2, window, window_size, channel, size_average=True, mask=1):
    mu1 = F.conv2d(img1, window, padding=window_size // 2, groups=channel)
    mu2 = F.conv2d(img2, window, padding=window_size // 2, groups=channel)

    mu1_sq = mu1.pow(2)
    mu2_sq = mu2.pow(2)
    mu1_mu2 = mu1 * mu2

    sigma1_sq = F.conv2d(img1 * img1, window, padding=window_size // 2, groups=channel) - mu1_sq
    sigma2_sq = F.conv2d(img2 * img2, window, padding=window_size // 2, groups=channel) - mu2_sq
    sigma12 = F.conv2d(img1 * img2, window, padding=window_size // 2, groups=channel) - mu1_mu2

    C1 = 0.01 ** 2
    C2 = 0.03 ** 2

    ssim_map = ((2 * mu1_mu2 + C1) * (2 * sigma12 + C2)) / ((mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2))
    # print(mask.shape,ssim_map.shape)
    ssim_map = ssim_map * mask

    ssim_map = torch.clamp((1.0 - ssim_map) / 2, min=0, max=1)
    if size_average:
        return ssim_map.mean()
    else:
        return ssim_map.mean(1).mean(1).mean(1)


def sigma_transformation(x):
    return torch.exp(2 * x) - 1


def Contrast(img1, img2, window_size=11, channel=1, eps=1e-6):
    ## img1 is the infrared image, img2 is the visible image
    window = create_window(window_size, channel)
    if img1.is_cuda:
        window = window.cuda(img1.get_device())
    window = window.type_as(img1)
    mu1 = F.conv2d(img1, window, padding=window_size // 2, groups=channel)
    mu2 = F.conv2d(img2, window, padding=window_size // 2, groups=channel)

    mu1_sq = mu1.pow(2)
    mu2_sq = mu2.pow(2)

    sigma1_sq = F.conv2d(img1 * img1, window, padding=window_size // 2, groups=channel) - mu1_sq  ## 写代码尝试显示一下图像的对比度图
    sigma2_sq = F.conv2d(img2 * img2, window, padding=window_size // 2, groups=channel) - mu2_sq

    sigma1 = sigma1_sq / (2 * (sigma1_sq + sigma2_sq) + eps)
    sigma2 = 1 - sigma1
    return sigma1, sigma2


class SSIMLoss(torch.nn.Module):
    def __init__(self, window_size=11, size_average=True):
        super(SSIMLoss, self).__init__()
        self.window_size = window_size
        self.size_average = size_average
        self.channel = 1
        self.window = create_window(window_size, self.channel)

    def forward(self, img1, img2, mask=1):
        (_, channel, _, _) = img1.size()
        if channel == self.channel and self.window.data.type() == img1.data.type():
            window = self.window
        else:
            window = create_window(self.window_size, channel)

            if img1.is_cuda:
                window = window.cuda(img1.get_device())
            window = window.type_as(img1)

            self.window = window
            self.channel = channel
        mask = torch.logical_and(img1 > 0, img2 > 0).float()
        for i in range(self.window_size // 2):
            mask = (F.conv2d(mask, window, padding=self.window_size // 2, groups=channel) > 0.8).float()
        return _ssim(img1, img2, window, self.window_size, channel, self.size_average, mask=mask)


def ssim(img1, img2, window_size=11, size_average=True):
    (_, channel, _, _) = img1.size()
    window = create_window(window_size, channel)

    if img1.is_cuda:
        window = window.cuda(img1.get_device())
    window = window.type_as(img1)

    return _ssim(img1, img2, window, window_size, channel, size_average)


def set_requires_grad(nets, requires_grad=False):
    """Set requies_grad=Fasle for all the networks to avoid unnecessary computations
    Parameters:
        nets (network list)   -- a list of networks
        requires_grad (bool)  -- whether the networks require gradients or not
    """
    if not isinstance(nets, list):
        nets = [nets]
    for net in nets:
        if net is not None:
            for param in net.parameters():
                param.requires_grad = requires_grad


class VGG19(torch.nn.Module):
    def __init__(self, requires_grad=False):
        super().__init__()
        vgg_pretrained_features = torchvision.models.vgg19(pretrained=True).features
        self.slice1 = torch.nn.Sequential()
        self.slice2 = torch.nn.Sequential()
        self.slice3 = torch.nn.Sequential()
        self.slice4 = torch.nn.Sequential()
        self.slice5 = torch.nn.Sequential()
        for x in range(2):
            self.slice1.add_module(str(x), vgg_pretrained_features[x])
        for x in range(2, 7):
            self.slice2.add_module(str(x), vgg_pretrained_features[x])
        for x in range(7, 12):
            self.slice3.add_module(str(x), vgg_pretrained_features[x])
        for x in range(12, 21):
            self.slice4.add_module(str(x), vgg_pretrained_features[x])
        for x in range(21, 30):
            self.slice5.add_module(str(x), vgg_pretrained_features[x])
        if not requires_grad:
            for param in self.parameters():
                param.requires_grad = False

    def forward(self, X):
        h_relu1 = self.slice1(X)  # torch.Size([1, 64, 256, 256])
        h_relu2 = self.slice2(h_relu1)  # torch.Size([1, 128, 128, 128])
        h_relu3 = self.slice3(h_relu2)  # torch.Size([1, 256, 64, 64])
        h_relu4 = self.slice4(h_relu3)  # torch.Size([1, 512, 32, 32])
        h_relu5 = self.slice5(h_relu4)  # torch.Size([1, 512, 16, 16])
        out = [h_relu1, h_relu2, h_relu3, h_relu4, h_relu5]
        return out


class VGGLoss(nn.Module):
    def __init__(self):
        super(VGGLoss, self).__init__()
        self.vgg = VGG19()
        if torch.cuda.is_available():
            self.vgg.cuda()
        self.vgg.eval()
        set_requires_grad(self.vgg, False)
        self.L1Loss = nn.L1Loss()
        self.criterion2 = nn.MSELoss()
        self.weights = [1.0 / 32, 1.0 / 16, 1.0 / 8, 1.0, 1.0]

    def forward(self, x, y):
        contentloss = 0
        if x.size(1) == 1:
            x = x.repeat(1, 3, 1, 1)
            y = y.repeat(1, 3, 1, 1)
        x_vgg = self.vgg(x)
        with torch.no_grad():
            y_vgg = self.vgg(y)

        contentloss += self.L1Loss(x_vgg[3], y_vgg[3].detach())
        return contentloss


class CharbonnierLoss(nn.Module):
    """Charbonnier Loss (L1)"""

    def __init__(self, eps=1e-3):
        super(CharbonnierLoss, self).__init__()
        self.eps = eps

    def forward(self, x, y):
        diff = x - y
        # loss = torch.sum(torch.sqrt(diff * diff + self.eps))
        loss = torch.mean(torch.sqrt((diff * diff) + (self.eps * self.eps)))
        return loss


def Fusion_loss(ir, vi, fu, weights=[1, 10, 10], device=None):
    sobelconv = Sobelxy(device)
    vi_grad_x, vi_grad_y = sobelconv(vi)
    ir_grad_x, ir_grad_y = sobelconv(ir)
    fu_grad_x, fu_grad_y = sobelconv(fu)
    grad_joint_x = torch.max(vi_grad_x, ir_grad_x)
    grad_joint_y = torch.max(vi_grad_y, ir_grad_y)

    loss_grad = F.l1_loss(grad_joint_x, fu_grad_x) + F.l1_loss(grad_joint_y, fu_grad_y)
    loss_corr = corr_loss(ir, vi, fu)
    loss_intensity = final_mse(ir, vi, fu) + 0 * F.l1_loss(fu, torch.max(ir, vi))
    loss_total = weights[0] * loss_corr + weights[1] * loss_grad + weights[2] * loss_intensity
    return loss_total, loss_intensity, loss_grad, loss_corr


class Fusionloss(nn.Module):
    def __init__(self, device):
        super(Fusionloss, self).__init__()
        self.sobelconv = Sobelxy(device)

    def forward(self, vi, ir, fu, mask=None):
        # 定义内容损失
        # 亮度
        # x_in_max=x_inf_origin
        # temp=(image_ir*x_y_origin)/(1.0-image_ir)+x_y_origin
        # white=torch.ones_like(image_ir)
        # temp=torch.min(white,temp)
        x_in_max = (torch.max(ir, vi))
        loss_in = F.l1_loss(x_in_max * (1 - mask), fu * (1 - mask)) + F.l1_loss(ir * mask, fu * mask)
        # 梯度
        vi_grad_x, vi_grad_y = self.sobelconv(vi)
        ir_grad_x, ir_grad_y = self.sobelconv(ir)
        fu_grad_x, fu_grad_y = self.sobelconv(fu)
        grad_joint_x = torch.max(vi_grad_x, ir_grad_x)
        grad_joint_y = torch.max(vi_grad_y, ir_grad_y)
        loss_grad = F.l1_loss(grad_joint_x, fu_grad_x) + F.l1_loss(grad_joint_y, fu_grad_y)
        # 内容损失
        loss_total = 5 * loss_in + loss_grad
        return loss_total, loss_in, loss_grad


class Sobelxy(nn.Module):
    def __init__(self, device):
        super(Sobelxy, self).__init__()
        kernelx = [[-1, 0, 1],
                   [-2, 0, 2],
                   [-1, 0, 1]]
        kernely = [[1, 2, 1],
                   [0, 0, 0],
                   [-1, -2, -1]]
        kernelx = torch.FloatTensor(kernelx).unsqueeze(0).unsqueeze(0)
        kernely = torch.FloatTensor(kernely).unsqueeze(0).unsqueeze(0)
        self.weightx = nn.Parameter(data=kernelx, requires_grad=False).to(device=device)
        self.weighty = nn.Parameter(data=kernely, requires_grad=False).to(device=device)

    def forward(self, x):
        sobelx = F.conv2d(x, self.weightx, padding=1)
        sobely = F.conv2d(x, self.weighty, padding=1)
        return torch.abs(sobelx), torch.abs(sobely)


def Re_loss(img1, img2, weights=[5, 5], mask=None, ir_flag=False):
    ## img1 is the reconstructed image, img2 is the reference image
    grad1 = KF.spatial_gradient(img1, order=2).abs().sum(dim=[1, 2])
    grad2 = KF.spatial_gradient(img2, order=2).abs().sum(dim=[1, 2])
    loss_intensity = F.l1_loss(img1, img2)
    loss_grad = F.l1_loss(grad1, grad2)
    loss_total = weights[0] * loss_intensity + weights[1] * loss_grad
    return loss_total, loss_intensity, loss_grad


def l1loss(img1, img2, mask=1, eps=1e-2):
    mask_ = torch.logical_and(img1 > 1e-2, img2 > 1e-2)
    mean_ = img1.mean(dim=[-1, -2], keepdim=True) + img2.mean(dim=[-1, -2], keepdim=True)
    mean_ = mean_.detach() / 2
    std_ = img1.std(dim=[-1, -2], keepdim=True) + img2.std(dim=[-1, -2], keepdim=True)
    std_ = std_.detach() / 2
    img1 = (img1 - mean_) / std_
    img2 = (img2 - mean_) / std_
    img1 = KF.gaussian_blur2d(img1, [3, 3], [1, 1]) * mask_
    img2 = KF.gaussian_blur2d(img2, [3, 3], [1, 1]) * mask_
    return ((img1 - img2) * mask).abs().clamp(min=eps).mean()


def l2loss(img1, img2, mask=1, eps=1e-2):
    mask_ = torch.logical_and(img1 > 1e-2, img2 > 1e-2)
    mean_ = img1.mean(dim=[-1, -2], keepdim=True) + img2.mean(dim=[-1, -2], keepdim=True)
    mean_ = mean_.detach() / 2
    std_ = img1.std(dim=[-1, -2], keepdim=True) + img2.std(dim=[-1, -2], keepdim=True)
    std_ = std_.detach() / 2
    img1 = (img1 - mean_) / std_
    img2 = (img2 - mean_) / std_
    img1 = KF.gaussian_blur2d(img1, [3, 3], [1, 1]) * mask_
    img2 = KF.gaussian_blur2d(img2, [3, 3], [1, 1]) * mask_
    return ((img1 - img2) * mask).abs().clamp(min=eps).pow(2).mean()


class gradientloss(nn.Module):
    def __init__(self):
        super(gradientloss, self).__init__()
        self.AP5 = nn.AvgPool2d(5, stride=1, padding=2).cuda()
        self.MP5 = nn.MaxPool2d(5, stride=1, padding=2).cuda()

    def forward(self, img1, img2, mask=1, eps=1e-2):
        # img1 = KF.gaussian_blur2d(img1,[7,7],[2,2])
        mask_ = torch.logical_and(img1 > 1e-2, img2 > 1e-2)
        mean_ = img1.mean(dim=[-1, -2], keepdim=True) + img2.mean(dim=[-1, -2], keepdim=True)
        mean_ = mean_.detach() / 2
        std_ = img1.std(dim=[-1, -2], keepdim=True) + img2.std(dim=[-1, -2], keepdim=True)
        std_ = std_.detach() / 2
        img1 = (img1 - mean_) / std_
        img2 = (img2 - mean_) / std_
        grad1 = KF.spatial_gradient(img1, order=2)
        grad2 = KF.spatial_gradient(img2, order=2)
        mask = mask.unsqueeze(1)
        # grad1 = self.AP5(self.MP5(grad1))
        # grad2 = self.AP5(self.MP5(grad2))
        # print((grad1-grad2).abs().mean())
        l = (((grad1 - grad2) + (grad1 - grad2).pow(2) * 10) * mask).abs().clamp(min=eps).mean()
        # l = l[...,5:-5,10:-10].mean()
        return l


class gradientloss(nn.Module):
    def __init__(self):
        super(gradientloss, self).__init__()

    def forward(self, img1, img2, mask=1, eps=1e-3):
        mean_ = img1.mean(dim=[-1, -2], keepdim=True) + img2.mean(dim=[-1, -2], keepdim=True)
        mean_ = mean_.detach() / 2
        std_ = img1.std(dim=[-1, -2], keepdim=True) + img2.std(dim=[-1, -2], keepdim=True)
        std_ = std_.detach() / 2
        img1 = (img1 - mean_) / std_
        img2 = (img2 - mean_) / std_
        grad1 = KF.spatial_gradient(img1, order=2)
        grad2 = KF.spatial_gradient(img2, order=2)
        mask = mask.unsqueeze(1)
        l = (((grad1 - grad2) + (grad1 - grad2).pow(2) * 10) * mask).abs().clamp(min=eps).mean()
        return l


def l2regularization(img):
    return img.pow(2).mean()


# def l1loss(img1,img2,mask=1,eps=1e-2):
#     img1 = KF.gaussian_blur2d(img1,[7,7],[2,2])
#     img2 = KF.gaussian_blur2d(img2,[7,7],[2,2])
#     return ((img1-img2)*mask).abs().clamp(min=eps).mean()

# def l2loss(img1,img2,mask=1,eps=1e-2):
#     img1 = KF.gaussian_blur2d(img1,[7,7],[2,2])
#     img2 = KF.gaussian_blur2d(img2,[7,7],[2,2])
#     return ((img1-img2)*mask).abs().clamp(min=eps).pow(2).mean()

# class gradientloss(nn.Module):
#     def __init__(self):
#         super(gradientloss,self).__init__()
#         self.AP5 = nn.AvgPool2d(5,stride=1,padding=2).cuda()
#         self.MP5 = nn.MaxPool2d(5,stride=1,padding=2).cuda()
#     def forward(self,img1,img2,mask=1,eps=1e-3):
#         #img1 = KF.gaussian_blur2d(img1,[7,7],[2,2])
#         #img2 = KF.gaussian_blur2d(img2,[7,7],[2,2])
#         grad1 = KF.spatial_gradient(img1,order=2).abs().sum(dim=[1,2])
#         grad2 = KF.spatial_gradient(img2,order=2).abs().sum(dim=[1,2])
#         # grad1 = self.AP5(self.MP5(grad1))
#         # grad2 = self.AP5(self.MP5(grad2))
#         l = ((grad1-grad2)*mask).abs().clamp(min=eps).mean()
#         return l

# def smoothloss(img):
#     grad = KF.spatial_gradient(img,order=2).mean(dim=1).abs().sum(dim=1)
#     return grad.clamp(min=1e-2,max=0.5).mean()
# a = torch.rand(1,2,256,256)
# a[:,1]=0
# smoothloss(a)
def orthogonal_loss(t):
    # C=A'A, a positive semi-definite matrix
    # should be close to I. For this, we require C
    # has eigen values close to 1
    c = torch.matmul(t, t)
    k = torch.linalg.eigvals(c)  # Get eigenvalues of C
    ortho_loss = torch.mean((k[0][0] - 1.0) ** 2) + torch.mean((k[0][1] - 1.0) ** 2)
    ortho_loss = ortho_loss.float()
    return ortho_loss


def feat_loss(feat1, feat2, grid=16):
    b, c, h, w = feat1.shape[0], feat1.shape[1], feat1.shape[2], feat1.shape[3]
    shift_x = np.random.randint(1, w // grid)
    shift_y = np.random.randint(1, h // grid)
    x = tuple(np.arange(grid) * w // grid + shift_x)
    y = tuple(np.arange(grid) * w // grid + shift_y)
    feat1_sampled = feat1[:, :, y, :]
    feat1_sampled = F.normalize(feat1_sampled[:, :, :, x], dim=1).view(b, c, -1).permute(0, 2, 1).contiguous().view(-1,
                                                                                                                    c)
    feat2_sampled = feat2[:, :, y, :]
    feat2_sampled = F.normalize(feat2_sampled[:, :, :, x], dim=1).view(b, c, -1).permute(0, 2, 1).contiguous().view(-1,
                                                                                                                    c)
    # .view(b,c,-1).permute(0,2,1).view(-1,c)
    featset = torch.cat([feat1_sampled, feat2_sampled])
    perseed = torch.randperm(featset.shape[0])
    featset = featset[perseed][0:feat1_sampled.shape[0]]
    simi_pos = (feat1_sampled * feat2_sampled).sum(dim=-1)
    simi_neg = (feat1_sampled * featset).sum(dim=-1) if torch.rand(1) > 0.5 else (feat2_sampled * featset).sum(dim=-1)
    loss = (simi_neg - simi_pos + 0.5).clamp(min=0.0).mean()
    return loss
