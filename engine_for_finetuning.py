# --------------------------------------------------------
# Image as a Foreign Language: BEiT Pretraining for Vision and Vision-Language Tasks (https://arxiv.org/abs/2208.10442)
# Github source: https://github.com/microsoft/unilm/tree/master/beit3
# Copyright (c) 2023 Microsoft
# Licensed under The MIT License [see LICENSE for details]
# --------------------------------------------------------'

import math
import sys
import json
import numpy as np
from typing import Iterable, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from timm.utils import ModelEma
from timm.utils import accuracy, ModelEma
from timm.loss import LabelSmoothingCrossEntropy, SoftTargetCrossEntropy
from sklearn.preprocessing import label_binarize
from sklearn.metrics import balanced_accuracy_score, f1_score, roc_auc_score, roc_curve
from sklearn.metrics import auc as calc_auc

import utils


class TaskHandler(object):
    def __init__(self) -> None:
        self.metric_logger = None
        self.split = None

    def train_batch(self, model, **kwargs):
        raise NotImplementedError()

    def eval_batch(self, model, **kwargs):
        raise NotImplementedError()

    def before_eval(self, metric_logger, data_loader, **kwargs):
        self.metric_logger = metric_logger
        self.split = data_loader.dataset.split

    def after_eval(self, **kwargs):
        raise NotImplementedError()


class SubtypingHandler(TaskHandler):
    def __init__(self, args) -> None:
        super().__init__()
        if args.label_smoothing > 0.:
            self.criterion = LabelSmoothingCrossEntropy(smoothing=args.label_smoothing)
        else:
            self.criterion = torch.nn.CrossEntropyLoss()
        self.probs = []
        self.labels = []

    def train_batch(self, model, x, label, metric_logger=None):
        logits = model(x=x) # 前向传播，得到模型输出的 logits（未归一化的类别分数）
        # print("rank:", utils.get_rank(), f"train_batch: logits={logits}, label={label}, slide_id={slide_id}")
        device = logits.device
        label = label.to(device)
        loss = self.criterion(logits, label)  # 计算交叉熵损失，作为训练目标
        if metric_logger is not None:
            batch_size = x.shape[0]
            metric_logger.meters['loss'].update(loss.item(), n=batch_size)
        return {
            "loss": loss,  # 计算交叉熵损失，作为训练目标返回
        }

    def before_eval(self, metric_logger, data_loader, **kwargs):
        self.probs.clear()  # 清空之前保存的预测概率列表，保证本次评估只统计当前数据
        self.labels.clear() # 清空之前保存的标签列表
        self.metric_logger = metric_logger  # 保存当前用于记录评估指标的 logger。

    def eval_batch(self, model, image, coord, label):

        logits = model(x=image, coord=coord)
        # print(utils.get_rank(), f"eval_batch: logits={logits}, label={label}")
        probs = F.softmax(logits, dim=1)
        batch_size = image.shape[0]
        device = logits.device
        label = label.to(device)
        acc = (logits.max(-1)[-1] == label).float().sum(0) * 100.0 / batch_size # logits：模型输出的原始分数（shape: [batch_size, num_classes]）。logits.max(-1)[-1]：对每个样本，找到最大分数对应的类别索引（即预测类别）。logits.max(-1) 返回 (values, indices)，[-1] 取 indices（即预测类别）。
        self.metric_logger.meters['acc'].update(acc.item(), n=batch_size)
        self.probs.append(probs)
        self.labels.append(label)

    
    def after_eval(self, data_items, **kwargs):
        print('* Acc {acc.global_avg:.3f}'.format(acc=self.metric_logger.acc))
        result_dict = {k: meter.global_avg for k, meter in self.metric_logger.meters.items()}
        all_probs = torch.cat(self.probs, dim=0)
        all_labels = torch.cat(self.labels, dim=0).tolist()
        n_classes = all_probs.size(-1)
        if n_classes == 2:
            auc_score = roc_auc_score(all_labels, all_probs[:, 1].tolist()) # all_probs[:, 1] 取的是每个样本属于“正类”（类别1）的概率
        else:
            aucs = []
            binary_labels = label_binarize(all_labels, classes=[i for i in range(n_classes)])   # 把多分类标签（如[0,2,1,2]）转为one-hot二值矩阵（如[[1,0,0],[0,0,1],[0,1,0],[0,0,1]]），每一列对应一个类别
            for class_idx in range(n_classes):
                if class_idx in all_labels: # 如果该类别在真实标签中出现过（即不是空类别）
                    fpr, tpr, _ = roc_curve(binary_labels[:, class_idx], all_probs[:, class_idx].tolist())  # binary_labels[:, class_idx] 是该类别的one-hot标签（1表示该样本属于该类别，0表示不属于），取对应列。all_probs[:, class_idx] 是模型预测该类别的概率。
                    print(calc_auc(fpr, tpr))   #  计算该类别的AUC分数
                    aucs.append(calc_auc(fpr, tpr))
                else:
                    print('nan')
                    aucs.append(float('nan'))

            auc_score = np.nanmean(np.array(aucs))

        # 计算并加入每个类别的准确率
        preds = all_probs.argmax(dim=1)
        all_labels_tensor = torch.tensor(all_labels, device=all_probs.device)
        for cls in range(n_classes):
            cls_mask = (all_labels_tensor == cls)
            cls_total = int(cls_mask.sum().item())
            if cls_total > 0:
                cls_correct = int((preds[cls_mask] == cls).sum().item())
                acc_cls = cls_correct / cls_total * 100.0
            else:
                acc_cls = float('nan')
            result_dict[f'acc_cls_{cls}'] = acc_cls
            print(f'Class {cls} - acc: {acc_cls:.3f} ({cls_correct}/{cls_total})')
        
        patient_results = {}    # 遍历所有样本，将每个样本的预测概率（prob）和真实标签（label），以图片路径（slide_id）为key，存入 patient_results 字典。
        for index in range(len(all_labels)):
            slide_id = data_items[index]["slide_id"]
            assert all_labels[index] == data_items[index]["label"]
            patient_results.update({slide_id: {'prob': all_probs[index, :].tolist(), 'label': all_labels[index]}})

        result_dict["auc"] = auc_score
        print("Acc: {} Auc: {}".format(result_dict["acc"], result_dict["auc"]))

        preds = all_probs.argmax(dim=1).cpu().numpy()
        all_labels_np = np.array(all_labels)

        # balanced accuracy
        balanced_acc = balanced_accuracy_score(all_labels_np, preds)
        result_dict["balanced_acc"] = balanced_acc
        print(f"Balanced Acc: {balanced_acc:.4f}")

        # weighted F1
        weighted_f1 = f1_score(all_labels_np, preds, average='weighted')
        result_dict["weighted_f1"] = weighted_f1
        print(f"Weighted F1: {weighted_f1:.4f}")

        assert result_dict['auc'] <= 1.0 and result_dict['balanced_acc'] <= 1.0 and result_dict['weighted_f1'] <= 1.0
        result_dict["score"] = result_dict['auc']
        return result_dict, "score"


def get_handler(args):
    if 'binary' in args.task or 'multiclass' in args.task or 'subtyping' in args.task:
        return SubtypingHandler(args)
    else:
        raise NotImplementedError("Sorry, %s is not support." % args.task)


def train_one_epoch(
        model: torch.nn.Module, data_loader: Iterable, 
        optimizer: torch.optim.Optimizer, device: torch.device, 
        handler: TaskHandler, epoch: int, start_steps: int, 
        lr_schedule_values: list, loss_scaler, max_norm: float = 0, 
        update_freq: int = 1, log_writer: Optional[utils.TensorboardLogger] = None, 
):
    torch.cuda.empty_cache()
    model.train(True)
    metric_logger = utils.MetricLogger(delimiter="  ")
    metric_logger.add_meter('lr', utils.SmoothedValue(window_size=1, fmt='{value:.6f}'))
    metric_logger.add_meter('min_lr', utils.SmoothedValue(window_size=1, fmt='{value:.6f}'))
    header = 'Epoch: [{}]'.format(epoch)
    print_freq = 10

    if loss_scaler is None:
        model.zero_grad()
        model.micro_steps = 0
    else:
        optimizer.zero_grad()

    for data_iter_step, data in enumerate(metric_logger.log_every(data_loader, print_freq, header)):    # 逐步从数据加载器（data_loader）中取出一个batch的数据，data_iter_step为当前步数（当前训练循环的迭代步数（即第几个batch，从0开始）。每处理一个batch，data_iter_step加1）。
        step = data_iter_step // update_freq    # 支持梯度累积（update_freq>1），step为累积步编号，global_step为全局训练步数，梯度累积步数。即每 update_freq 个batch才进行一次参数更新（反向传播和优化器step），常用于显存不足时模拟大batch训练。
        global_step = start_steps + step  # global training iteration，全局训练步数（通常用于学习率调度等），等于本轮起始步数（start_steps 是本轮训练开始时的全局步数（如断点续训时用））加上当前累积步
        # Update LR & WD for the first acc 按计划表动态调整每个参数组的学习率
        if lr_schedule_values is not None and data_iter_step % update_freq == 0:
            for i, param_group in enumerate(optimizer.param_groups):
                if lr_schedule_values is not None:
                    param_group["lr"] = lr_schedule_values[global_step] * param_group["lr_scale"]   # 每个 epoch、每个训练步，每一层（或参数组）都有自己当前的学习率。lr_schedule_values[global_step]：这是当前训练步数对应的基础学习率，由学习率调度器（如余弦退火）生成，随着训练进程动态变化。param_group["lr_scale"]：这是该参数组的学习率缩放因子，通常用于分层学习率衰减。模型不同层可以设置不同的缩放因子，让靠近输入的层学习率更小，靠近输出的层学习率更大。
        # put input data into cuda
        for tensor_key in data.keys():  # 把每个输入张量搬到GPU
            if isinstance(data[tensor_key], torch.Tensor):
                data[tensor_key] = data[tensor_key].to(device, non_blocking=True)  # 当前 batch 中某个 key（如 "image"、"label"）对应的张量
            if loss_scaler is None and tensor_key.startswith("image"):
                data[tensor_key] = data[tensor_key].half()

        if loss_scaler is None: # 不使用混合精度（AMP），直接用普通精度（float32 或 float16）进行前向和反向传播。loss_scaler 是混合精度训练（AMP, Automatic Mixed Precision）中的损失缩放器，用于防止 float16 训练时的数值下溢，提高训练稳定性和效率，loss_scaler 的作用是：把 loss 乘以一个较大的缩放因子（scale），再反向传播，最后把梯度除以同样的因子，这样可以让梯度保持在合适的数值范围
            results = handler.train_batch(model, x=data["image"], label=data["label"], metric_logger=metric_logger)    # 调用任务处理器的 train_batch 方法，执行前向传播和损失计算，返回结果字典
        else:
            with torch.cuda.amp.autocast(): # 使用 torch.cuda.amp.autocast()，启用自动混合精度（AMP），在前向传播时自动将部分操作切换到 float16，提高训练速度和显存利用率
                results = handler.train_batch(model, x=data["image"], label=data["label"], metric_logger=metric_logger) # 调用任务处理器的 train_batch 方法，执行前向传播和损失计算，返回结果字典

        loss = results.pop("loss")  # 从结果字典中取出损失张量，并从字典中删除该项
        loss_value = loss.item()    # 获取损失的标量值（Python float）

        if not math.isfinite(loss_value):   # 检查损失是否为无穷或NaN，若异常则终止训练
            print("Loss is {}, stopping training".format(loss_value))
            sys.exit(1)

        if loss_scaler is None:
            loss /= update_freq # 梯度累积时，先把损失除以累积步数
            model.backward(loss)    # # 反向传播，累积梯度
            model.step()    # DeepSpeed 会自动处理梯度累积和参数更新（自动判断是否需要进行更新），你每个 batch 都会调用 model.step()，但只有在累积到 update_freq 个 batch 时才会真正更新一次参数，其余时候只是累积梯度
            grad_norm = None
            loss_scale_value = utils.get_loss_scale_for_deepspeed(model)
        else:   # 混合精度训练（AMP）+ 梯度累积场景下的反向传播与参数更新流程
            # this attribute is added by timm on one optimizer (adahessian)
            is_second_order = hasattr(optimizer, 'is_second_order') and optimizer.is_second_order   # 检查优化器是否为二阶优化器（如 Adahessian），决定是否在反向传播时创建二阶导数图
            loss /= update_freq # 每个 batch 的 loss 先除以累积步数，保证累积后梯度与大 batch 等价
            grad_norm = loss_scaler(loss, optimizer, clip_grad=max_norm,
                                    parameters=model.parameters(), create_graph=is_second_order,
                                    update_grad=(data_iter_step + 1) % update_freq == 0)    # 用 loss_scaler 执行一次反向传播、梯度缩放和梯度裁剪的过程，grad_norm 是裁剪后的梯度范数，用于监控训练稳定性，loss_scaler = NativeScaler()，这里是实际调用 loss_scaler 完成一次训练步的反向传播和梯度处理
            if (data_iter_step + 1) % update_freq == 0:
                optimizer.zero_grad()
            loss_scale_value = loss_scaler.state_dict()["scale"]    # 在使用 float16（半精度）训练时，数值范围变小，容易出现梯度下溢（变成0），导致模型无法学习。为了解决这个问题，PyTorch AMP 会自动给损失乘一个较大的缩放因子（loss scale），让反向传播时的梯度变大，避免下溢

        torch.cuda.synchronize()

        metric_logger.update(loss=loss_value)   # 这个记录的就是真正的损失值，不需要再乘以一个缩放因子
        metric_logger.update(loss_scale=loss_scale_value)
        min_lr = 10.
        max_lr = 0.
        for group in optimizer.param_groups:
            min_lr = min(min_lr, group["lr"])   # group["lr"]：当前参数组的学习率，会不断进行更新
            max_lr = max(max_lr, group["lr"])

        metric_logger.update(lr=max_lr)
        metric_logger.update(min_lr=min_lr)
        weight_decay_value = None
        for group in optimizer.param_groups:
            if group["weight_decay"] > 0:
                weight_decay_value = group["weight_decay"]
        metric_logger.update(weight_decay=weight_decay_value)
        metric_logger.update(grad_norm=grad_norm)

        if log_writer is not None:
            kwargs = {
                "loss": loss_value, 
            }
            for key in results:
                kwargs[key] = results[key]
            log_writer.update(head="train", **kwargs)

            kwargs = {
                "loss_scale": loss_scale_value, 
                "lr": max_lr, 
                "min_lr": min_lr, 
                "weight_decay": weight_decay_value, 
                "grad_norm": grad_norm, 
            }
            log_writer.update(head="opt", **kwargs)
            log_writer.set_step()

    # gather the stats from all processes
    metric_logger.synchronize_between_processes()
    print("Averaged stats:", metric_logger)
    return {k: meter.global_avg for k, meter in metric_logger.meters.items()}


@torch.no_grad()
def evaluate(data_loader, model, device, handler):
    metric_logger = utils.MetricLogger(delimiter="  ")
    header = 'Test:'

    # switch to evaluation mode
    model.eval()
    handler.before_eval(metric_logger=metric_logger, data_loader=data_loader)

    for data in metric_logger.log_every(data_loader, 10, header):
        for tensor_key in data.keys():
            if isinstance(data[tensor_key], torch.Tensor):
                data[tensor_key] = data[tensor_key].to(device, non_blocking=True)

        with torch.cuda.amp.autocast():
            handler.eval_batch(model=model, image=data["image"], coord=data["coord"], label=data["label"])  # 调用任务处理器的 eval_batch 方法，执行前向传播和指标计算

    # gather the stats from all processes
    metric_logger.synchronize_between_processes()

    return handler.after_eval(data_loader.dataset.items)
