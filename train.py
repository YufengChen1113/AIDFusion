import datetime
import os
from time import time

import torch
import torch.nn.functional as F

from AIDFusion import AIDFusion
from create_dataset import MSRSData
from losses import Fusion_loss, Re_loss
from optimizer import Optimizer
from options import TrainOptions
from saver import Saver
from utils import RGB2YCrCb, logger_config


def main():
    # parse options
    parser = TrainOptions()
    opts = parser.parse()
    # define model, optimiser and scheduler
    device = torch.device("cuda:{}".format(opts.gpu) if torch.cuda.is_available() else "cpu")
    model = AIDFusion(opts.class_nb).to(device)
    # define dataset
    train_dataset = MSRSData(opts)
    train_loader = torch.utils.data.DataLoader(
        dataset=train_dataset,
        batch_size=opts.batch_size,
        num_workers=opts.nThreads,
        shuffle=True)
    ep_iter = len(train_loader)
    max_iter = opts.n_ep * ep_iter
    print('Training iter: {}'.format(max_iter))
    momentum = 0.9
    weight_decay = 5e-4
    lr_start = opts.lr
    power = 0.9
    warmup_steps = 1000
    warmup_start_lr = 1e-5
    optimizer = Optimizer(
        model=model,
        lr0=lr_start,
        momentum=momentum,
        wd=weight_decay,
        warmup_steps=warmup_steps,
        warmup_start_lr=warmup_start_lr,
        max_iter=max_iter,
        power=power)
    log_dir = os.path.join(opts.display_dir, 'logger', opts.name)
    os.makedirs(log_dir, exist_ok=True)
    log_path = os.path.join(log_dir, 'log.txt')
    logger = logger_config(log_path=log_path, logging_name='Timer')

    multi_task_trainer(train_loader, model, device, optimizer, opts, logger)


def multi_task_trainer(train_loader, multi_task_model, device, optimizer, opt, logger):
    total_it = 0
    total_epoch = opt.n_ep
    saver = Saver(opt)

    start = glob_st = time()

    for ep in range(total_epoch):
        multi_task_model.train()
        epoch_fusion_loss = 0.0
        epoch_vi_re_loss = 0.0
        epoch_ir_re_loss = 0.0
        for img_ir, img_vi in train_loader:
            total_it += 1
            img_ir = img_ir.to(device)
            img_vi = img_vi.to(device)
            vi_Y, _, _ = RGB2YCrCb(img_vi)
            fused_img, re_vi, re_ir, fused_img2, fused_img3, fused_img4, fused_img5 = multi_task_model(img_vi, img_ir)
            optimizer.zero_grad()

            vi_Y2 = F.max_pool2d(vi_Y, kernel_size=2, stride=2)
            vi_Y3 = F.max_pool2d(vi_Y2, kernel_size=2, stride=2)
            vi_Y4 = F.max_pool2d(vi_Y3, kernel_size=2, stride=2)
            vi_Y5 = F.max_pool2d(vi_Y4, kernel_size=2, stride=2)
            img_ir2 = F.max_pool2d(img_ir, kernel_size=2, stride=2)
            img_ir3 = F.max_pool2d(img_ir2, kernel_size=2, stride=2)
            img_ir4 = F.max_pool2d(img_ir3, kernel_size=2, stride=2)
            img_ir5 = F.max_pool2d(img_ir4, kernel_size=2, stride=2)

            fusion_loss1, int_loss, grad_loss, corr_loss = Fusion_loss(vi_Y, img_ir, fused_img, weights=[1, 10, 10], device=device)
            fusion_loss2, _, _, _ = Fusion_loss(vi_Y2, img_ir2, fused_img2, weights=[0, 5, 10], device=device)
            fusion_loss3, _, _, _ = Fusion_loss(vi_Y3, img_ir3, fused_img3, weights=[0, 4, 10], device=device)
            fusion_loss4, _, _, _ = Fusion_loss(vi_Y4, img_ir4, fused_img4, weights=[0, 2, 10], device=device)
            fusion_loss5, _, _, _ = Fusion_loss(vi_Y5, img_ir5, fused_img5, weights=[0, 0, 10], device=device)

            vi_re_loss, vi_int_loss, vi_grad_loss = Re_loss(re_vi, vi_Y, ir_flag=False)
            ir_re_loss, ir_int_loss, ir_grad_loss = Re_loss(re_ir, img_ir, ir_flag=True)

            if (ep + 1) > 0 and (ep + 1) <= (total_epoch // 2 + 0 * total_epoch // 10):
                train_loss = 1 * fusion_loss1 + 10 * vi_re_loss + 10 * ir_re_loss
            elif (ep + 1) > (total_epoch // 2 + 0 * total_epoch // 10) and (ep + 1) <= (
                    total_epoch // 2 + 1 * total_epoch // 10):
                total_loss = fusion_loss1 + fusion_loss2
                w1 = fusion_loss1 / total_loss
                w2 = fusion_loss2 / total_loss
                train_loss = (1 + w1) * fusion_loss1 + w2 * fusion_loss2 + 10 * vi_re_loss + 10 * ir_re_loss
            elif (ep + 1) > (total_epoch // 2 + 1 * total_epoch // 10) and (ep + 1) <= (
                    total_epoch // 2 + 2 * total_epoch // 10):
                total_loss = fusion_loss1 + fusion_loss2 + fusion_loss3
                w1 = fusion_loss1 / total_loss
                w2 = fusion_loss2 / total_loss
                w3 = fusion_loss3 / total_loss
                train_loss = (1 + w1) * fusion_loss1 + w2 * fusion_loss2 + w3 * fusion_loss3 + 10 * vi_re_loss + 10 * ir_re_loss
            elif (ep + 1) > (total_epoch // 2 + 2 * total_epoch // 10) and (ep + 1) <= (
                    total_epoch // 2 + 3 * total_epoch // 10):
                total_loss = fusion_loss1 + fusion_loss2 + fusion_loss3 + fusion_loss4
                w1 = fusion_loss1 / total_loss
                w2 = fusion_loss2 / total_loss
                w3 = fusion_loss3 / total_loss
                w4 = fusion_loss4 / total_loss
                train_loss = (1 + w1) * fusion_loss1 + w2 * fusion_loss2 + w3 * fusion_loss3 + w4 * fusion_loss4 + 10 * vi_re_loss + 10 * ir_re_loss
            else:
                total_loss = fusion_loss1 + fusion_loss2 + fusion_loss3 + fusion_loss4 + fusion_loss5
                w1 = fusion_loss1 / total_loss
                w2 = fusion_loss2 / total_loss
                w3 = fusion_loss3 / total_loss
                w4 = fusion_loss4 / total_loss
                w5 = fusion_loss5 / total_loss
                train_loss = (1 + w1) * fusion_loss1 + w2 * fusion_loss2 + w3 * fusion_loss3 + w4 * fusion_loss4 + w5 * fusion_loss5 + 10 * vi_re_loss + 10 * ir_re_loss
            train_loss.backward()
            optimizer.step()

            epoch_fusion_loss += fusion_loss1.item()
            epoch_vi_re_loss += vi_re_loss.item()
            epoch_ir_re_loss += ir_re_loss.item()

        avg_fusion_loss = epoch_fusion_loss / len(train_loader)
        avg_vi_re_loss = epoch_vi_re_loss / len(train_loader)
        avg_ir_re_loss = epoch_ir_re_loss / len(train_loader)

        lr = optimizer.get_lr()
        end = time()
        training_time, glob_t_intv = end - start, end - glob_st
        now_it = total_it
        eta = int((total_epoch * len(train_loader) - now_it) * (glob_t_intv / (now_it)))
        eta = str(datetime.timedelta(seconds=eta))
        logger.info(
            'ep: [{}/{}], learning rate: {:.6f}, time consuming: {:.2f}s, fusion loss: {:.4f}, vi rec loss: {:.4f}, ir rec loss: {:.4f}'.format(
                ep + 1, total_epoch, lr, training_time, avg_fusion_loss, avg_vi_re_loss, avg_ir_re_loss))
        logger.info(
            'grad loss: [{:.4f}], int loss: [{:.4f}], corr loss: [{:.4f}], Eta: {}\n'.format(
                grad_loss.item(), int_loss.item(), corr_loss.item(), eta))

        start = time()

        if (ep + 1) % opt.model_save_freq == 0:
            if (ep + 1) > (opt.n_ep - 20):
                saver.write_model(ep, total_it, multi_task_model, optimizer.optim, device)


if __name__ == '__main__':
    main()
