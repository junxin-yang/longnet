# --------------------------------------------------------
# Image as a Foreign Language: BEiT Pretraining for Vision and Vision-Language Tasks (https://arxiv.org/abs/2208.10442)
# Github source: https://github.com/microsoft/unilm/tree/master/beit3
# Copyright (c) 2023 Microsoft
# Licensed under The MIT License [see LICENSE for details]
# --------------------------------------------------------'

import datetime
import io
import os
import math
import time
import json
import argparse
import numpy as np
from pathlib import Path
from collections import defaultdict, deque
from timm.utils import get_state_dict

import torch
torch.autograd.set_detect_anomaly(True)
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F

# from torchmetrics import Metric
from tensorboardX import SummaryWriter

from pos_embed import interpolate_pos_embed


def bool_flag(s):
    """
    Parse boolean arguments from the command line.
    """
    FALSY_STRINGS = {"off", "false", "0"}
    TRUTHY_STRINGS = {"on", "true", "1"}
    if s.lower() in FALSY_STRINGS:
        return False
    elif s.lower() in TRUTHY_STRINGS:
        return True
    else:
        raise argparse.ArgumentTypeError("invalid value for a boolean flag")


class SmoothedValue(object):
    """Track a series of values and provide access to smoothed values over a
    window or the global series average.
    """

    def __init__(self, window_size=20, fmt=None):
        if fmt is None:
            fmt = "{median:.4f} ({global_avg:.4f})"
        self.deque = deque(maxlen=window_size)
        self.total = 0.0
        self.count = 0
        self.fmt = fmt

    def update(self, value, n=1):
        self.deque.append(value)
        self.count += n
        self.total += value * n

    def synchronize_between_processes(self):
        """
        Warning: does not synchronize the deque!
        """
        if not is_dist_avail_and_initialized():
            return
        t = torch.tensor([self.count, self.total], dtype=torch.float64, device='cuda')
        dist.barrier()
        dist.all_reduce(t)
        t = t.tolist()
        self.count = int(t[0])
        self.total = t[1]

    @property
    def median(self):
        d = torch.tensor(list(self.deque))
        return d.median().item()

    @property
    def avg(self):
        d = torch.tensor(list(self.deque), dtype=torch.float32)
        return d.mean().item()

    @property
    def global_avg(self):
        return self.total / self.count

    @property
    def max(self):
        return max(self.deque)

    @property
    def value(self):
        return self.deque[-1]

    def __str__(self):
        return self.fmt.format(
            median=self.median,
            avg=self.avg,
            global_avg=self.global_avg,
            max=self.max,
            value=self.value)


class MetricLogger(object):
    def __init__(self, delimiter="\t"):
        self.meters = defaultdict(SmoothedValue)    # 使用 defaultdict 来存储多个 SmoothedValue 实例，每个实例对应一个指标名称
        self.delimiter = delimiter

    def update(self, **kwargs):
        for k, v in kwargs.items():
            if v is None:
                continue
            if isinstance(v, torch.Tensor):
                v = v.item()
            assert isinstance(v, (float, int))
            self.meters[k].update(v)    # 字典添加或更新对应指标的 SmoothedValue 实例

    def __getattr__(self, attr):
        if attr in self.meters:
            return self.meters[attr]
        if attr in self.__dict__:
            return self.__dict__[attr]
        raise AttributeError("'{}' object has no attribute '{}'".format(
            type(self).__name__, attr))

    def __str__(self):
        loss_str = []
        for name, meter in self.meters.items():
            loss_str.append(
                "{}: {}".format(name, str(meter))
            )
        return self.delimiter.join(loss_str)

    def synchronize_between_processes(self):
        for meter in self.meters.values():
            meter.synchronize_between_processes()

    def add_meter(self, name, meter):
        self.meters[name] = meter

    def log_every(self, iterable, print_freq, header=None):
        i = 0
        if not header:
            header = ''
        start_time = time.time()
        end = time.time()
        iter_time = SmoothedValue(fmt='{avg:.4f}')
        data_time = SmoothedValue(fmt='{avg:.4f}')
        space_fmt = ':' + str(len(str(len(iterable)))) + 'd'
        log_msg = [
            header,
            '[{0' + space_fmt + '}/{1}]',
            'eta: {eta}',
            '{meters}',
            'time: {time}',
            'data: {data}'
        ]
        if torch.cuda.is_available():
            log_msg.append('max mem: {memory:.0f}')
        log_msg = self.delimiter.join(log_msg)
        MB = 1024.0 * 1024.0
        for obj in iterable:
            data_time.update(time.time() - end)
            yield obj
            iter_time.update(time.time() - end)
            if i % print_freq == 0 or i == len(iterable) - 1:
                eta_seconds = iter_time.global_avg * (len(iterable) - i)
                eta_string = str(datetime.timedelta(seconds=int(eta_seconds)))
                if torch.cuda.is_available():
                    print(log_msg.format(
                        i, len(iterable), eta=eta_string,
                        meters=str(self),
                        time=str(iter_time), data=str(data_time),
                        memory=torch.cuda.max_memory_allocated() / MB))
                else:
                    print(log_msg.format(
                        i, len(iterable), eta=eta_string,
                        meters=str(self),
                        time=str(iter_time), data=str(data_time)))
            i += 1
            end = time.time()
        total_time = time.time() - start_time
        total_time_str = str(datetime.timedelta(seconds=int(total_time)))
        print('{} Total time: {} ({:.4f} s / it)'.format(
            header, total_time_str, total_time / len(iterable)))


class TensorboardLogger(object):
    def __init__(self, log_dir):
        self.writer = SummaryWriter(logdir=log_dir)
        self.step = 0

    def set_step(self, step=None):
        if step is not None:
            self.step = step
        else:
            self.step += 1

    def update(self, head='scalar', step=None, **kwargs):
        for k, v in kwargs.items():
            if v is None:
                continue
            if isinstance(v, torch.Tensor):
                v = v.item()
            assert isinstance(v, (float, int))
            self.writer.add_scalar(head + "/" + k, v, self.step if step is None else step)

    def flush(self):
        self.writer.flush()


def _load_checkpoint_for_ema(model_ema, checkpoint):
    """
    Workaround for ModelEma._load_checkpoint to accept an already-loaded object
    """
    mem_file = io.BytesIO()
    torch.save(checkpoint, mem_file)
    mem_file.seek(0)
    model_ema._load_checkpoint(mem_file)


def setup_for_distributed(is_master):
    """
    This function disables printing when not in master process
    """
    import builtins as __builtin__
    builtin_print = __builtin__.print

    def print(*args, **kwargs):
        force = kwargs.pop('force', False)
        if is_master or force:
            builtin_print(*args, **kwargs)

    __builtin__.print = print


def is_dist_avail_and_initialized():
    if not dist.is_available(): # 检查 PyTorch 是否支持分布式（Distributed）功能
        return False
    if not dist.is_initialized():   # 检查分布式环境是否已经被初始化
        return False
    return True


def get_world_size():
    if not is_dist_avail_and_initialized(): # 如果当前没有可用或已初始化的分布式环境（如单卡训练），就返回 1
        return 1
    return dist.get_world_size()    # 如果分布式环境已初始化，则调用 dist.get_world_size() 返回总进程数


def get_rank(): # 获取当前进程的分布式编号（rank）
    if not is_dist_avail_and_initialized(): # 检查 PyTorch 是否支持分布式，并且分布式环境已经初始化
        print("Distributed not available or not initialized, returning rank 0")
        return 0
    return dist.get_rank()  # 返回当前进程的 rank（编号）


def is_main_process():
    return get_rank() == 0


def save_on_master(*args, **kwargs):
    if is_main_process():
        torch.save(*args, **kwargs)


def _get_rank_env():
    if "RANK" in os.environ:
        return int(os.environ["RANK"])
    else:
        return int(os.environ['OMPI_COMM_WORLD_RANK'])


def _get_local_rank_env():
    if "LOCAL_RANK" in os.environ:
        return int(os.environ["LOCAL_RANK"])
    else:
        return int(os.environ['OMPI_COMM_WORLD_LOCAL_RANK'])


def _get_world_size_env():
    if "WORLD_SIZE" in os.environ:
        return int(os.environ["WORLD_SIZE"])
    else:
        return int(os.environ['OMPI_COMM_WORLD_SIZE'])


# The implementation code is modified from DeiT (https://github.com/facebookresearch/deit.git)
def init_distributed_mode(args):
    if args.dist_on_itp:
        args.rank = _get_rank_env()
        args.world_size = _get_world_size_env()  # int(os.environ['OMPI_COMM_WORLD_SIZE'])
        args.gpu = _get_local_rank_env()
        args.dist_url = "tcp://%s:%s" % (os.environ['MASTER_IP'], os.environ['MASTER_PORT'])
        os.environ['LOCAL_RANK'] = str(args.gpu)
        os.environ['RANK'] = str(args.rank)
        os.environ['WORLD_SIZE'] = str(args.world_size)
        # ["RANK", "WORLD_SIZE", "MASTER_ADDR", "MASTER_PORT", "LOCAL_RANK"]
    elif 'RANK' in os.environ and 'WORLD_SIZE' in os.environ:   # 如果环境变量里有 RANK 和 WORLD_SIZE，说明是用 PyTorch 官方分布式启动方式（如 torch.distributed.launch）。直接从环境变量读取 rank、world_size、gpu 编号。
        args.rank = int(os.environ["RANK"])
        args.world_size = int(os.environ['WORLD_SIZE'])
        args.gpu = int(os.environ['LOCAL_RANK'])
    elif 'SLURM_PROCID' in os.environ:
        args.rank = int(os.environ['SLURM_PROCID'])
        args.gpu = args.rank % torch.cuda.device_count()
    else:
        print('Not using distributed mode')
        args.distributed = False
        return

    args.distributed = True

    torch.cuda.set_device(args.gpu)
    args.dist_backend = 'nccl'
    print('| distributed init (rank {}): {}, gpu {}'.format(
        args.rank, args.dist_url, args.gpu), flush=True)
    torch.distributed.init_process_group(
        backend=args.dist_backend, init_method=args.dist_url,
        world_size=args.world_size, rank=args.rank,
        timeout=datetime.timedelta(0, 7200)
    )
    torch.distributed.barrier()
    setup_for_distributed(args.rank == 0)


def load_state_dict(model, state_dict, prefix='', ignore_missing="relative_position_index"):
    missing_keys = []
    unexpected_keys = []
    error_msgs = []
    # copy state_dict so _load_from_state_dict can modify it
    metadata = getattr(state_dict, '_metadata', None)
    state_dict = state_dict.copy()
    if metadata is not None:
        state_dict._metadata = metadata

    def load(module, prefix=''):
        local_metadata = {} if metadata is None else metadata.get(
            prefix[:-1], {})
        module._load_from_state_dict(
            state_dict, prefix, local_metadata, True, missing_keys, unexpected_keys, error_msgs)
        for name, child in module._modules.items():
            if child is not None:
                load(child, prefix + name + '.')

    load(model, prefix=prefix)

    warn_missing_keys = []
    ignore_missing_keys = []
    for key in missing_keys:
        keep_flag = True
        for ignore_key in ignore_missing.split('|'):
            if ignore_key in key:
                keep_flag = False
                break
        if keep_flag:
            warn_missing_keys.append(key)
        else:
            ignore_missing_keys.append(key)

    missing_keys = warn_missing_keys

    if len(missing_keys) > 0:
        print("Weights of {} not initialized from pretrained model: {}".format(
            model.__class__.__name__, missing_keys))
    if len(unexpected_keys) > 0:
        print("Weights from pretrained model not used in {}: {}".format(
            model.__class__.__name__, unexpected_keys))
    if len(ignore_missing_keys) > 0:
        print("Ignored weights of {} not initialized from pretrained model: {}".format(
            model.__class__.__name__, ignore_missing_keys))
    if len(error_msgs) > 0:
        print('\n'.join(error_msgs))


class NativeScalerWithGradNormCount:
    state_dict_key = "amp_scaler"

    def __init__(self):
        self._scaler = torch.cuda.amp.GradScaler()

    def __call__(self, loss, optimizer, clip_grad=None, parameters=None, create_graph=False, update_grad=True):
        self._scaler.scale(loss).backward(create_graph=create_graph)
        if update_grad:
            if clip_grad is not None:
                assert parameters is not None
                self._scaler.unscale_(optimizer)
                norm = torch.nn.utils.clip_grad_norm_(parameters, clip_grad)
            else:
                self._scaler.unscale_(optimizer)
                norm = get_grad_norm_(parameters)
            
            self._scaler.step(optimizer)
            self._scaler.update()
        else:
            norm = None
        return norm

    def state_dict(self):
        return self._scaler.state_dict()

    def load_state_dict(self, state_dict):
        self._scaler.load_state_dict(state_dict)


def get_grad_norm_(parameters, norm_type: float = 2.0) -> torch.Tensor:
    if isinstance(parameters, torch.Tensor):
        parameters = [parameters]
    parameters = [p for p in parameters if p.grad is not None]  # 只保留有梯度的参数（有些参数可能没有参与反向传播）
    norm_type = float(norm_type)
    if len(parameters) == 0:    # 如果没有任何参数有梯度，则返回 0
        return torch.tensor(0.)
    device = parameters[0].grad.device  # 获取第一个参数的梯度所在设备
    if norm_type == math.inf:   # 如果范数类型是无穷范数，则计算所有参数梯度的最大绝对值
        total_norm = max(p.grad.detach().abs().max().to(device) for p in parameters)
    else:   # 否则，先对每个参数的梯度求 norm_type 范数（比如L2范数），再把所有参数的范数拼成一个向量，对这个向量再求一次
        total_norm = torch.norm(torch.stack([torch.norm(p.grad.detach(), norm_type).to(device) for p in parameters]), norm_type)    # 得到一个标量，torch.norm(p.grad.detach(), norm_type)：计算每个参数的梯度的 norm_type 范数（比如 L2 范数）。得到每个参数的梯度“大小”。 torch.stack([...])：把所有参数的梯度范数拼成一个向量。 torch.norm(..., norm_type)：对这个向量再求一次 norm_type 范数，得到所有参数梯度的整体“大小”。
    return total_norm


def cosine_scheduler(base_value, final_value, epochs, niter_per_ep, warmup_epochs=0,
                     start_warmup_value=0, warmup_steps=-1, sched_type="cos"):
    warmup_schedule = np.array([])  # 默认为空的预热调度
    warmup_iters = warmup_epochs * niter_per_ep # 计算预热阶段的总迭代次数，niter_per_ep：每个 epoch 的迭代次数（通常是每个 epoch 的 batch 数），warmup_epochs：预热阶段的 epoch 数
    if warmup_steps > 0:    # 如果指定了预热步数，则覆盖之前计算的预热迭代次数
        warmup_iters = warmup_steps
    print("Set warmup steps = %d" % warmup_iters)   # 打印预热迭代次数，方便调试
    if warmup_epochs > 0:   # 如果预热阶段大于 0
        warmup_schedule = np.linspace(start_warmup_value, base_value, warmup_iters) # 生成线性预热调度，从 start_warmup_value 线性增加到 base_value

    if sched_type == "cos":  # 余弦退火调度
        iters = np.arange(epochs * niter_per_ep - warmup_iters) # 计算剩余训练阶段的迭代次数（去掉预热阶段），得到一个从 0 到 N-1 的整数序列
        schedule = np.array([
            final_value + 0.5 * (base_value - final_value) * (1 + math.cos(math.pi * i / (len(iters)))) for i in iters])    # 计算余弦退火调度值，对每个迭代步 i，计算当前的学习率（或其它调度值），base_value：初始学习率，final_value：最终学习率，i：当前迭代步，len(iters)：总迭代步数，这个公式会让学习率从 base_value 逐步下降到 final_value，下降曲线是一个余弦函数，前期下降慢，后期下降快，最后趋于 final_value
    elif sched_type == "linear":    # 线性退火调度
        schedule = np.linspace(base_value, final_value, epochs * niter_per_ep - warmup_iters)   # 生成线性退火调度，从 base_value 线性减少到 final_value
    else:
        raise NotImplementedError()

    schedule = np.concatenate((warmup_schedule, schedule))  # 将预热调度和训练调度拼接在一起，形成完整的学习率调度

    assert len(schedule) == epochs * niter_per_ep
    return schedule


def save_model(args, epoch, model, model_without_ddp, optimizer, loss_scaler, model_ema=None):
    output_dir = Path(args.output_dir)
    if loss_scaler is not None: # 如果 loss_scaler 不为 None，说明是普通 PyTorch/AMP 训练，采用常规保存方式
        checkpoint_paths = [output_dir / ('checkpoint-%s.pth' % epoch)]
        for checkpoint_path in checkpoint_paths:
            to_save = {
                'model': model_without_ddp.state_dict(),
                'optimizer': optimizer.state_dict(),
                'epoch': epoch,
                'scaler': loss_scaler.state_dict(),
                'args': args,
            }

            if model_ema is not None:
                to_save['model_ema'] = get_state_dict(model_ema)

            save_on_master(to_save, checkpoint_path)
    else:   # DeepSpeed 保存
        client_state = {'epoch': epoch, "args": args}   # DeepSpeed 只保存 epoch 和 args
        if model_ema is not None:
            client_state['model_ema'] = get_state_dict(model_ema)
        model.save_checkpoint(save_dir=args.output_dir, tag="checkpoint-%s" % epoch, client_state=client_state) # 调用 model.save_checkpoint，由 DeepSpeed 负责保存模型和优化器等全部状态


def auto_load_model(args, model, model_without_ddp, optimizer, loss_scaler, model_ema=None):
    output_dir = Path(args.output_dir)
    if loss_scaler is not None: # 如果 loss_scaler 不为 None，说明是普通 PyTorch/AMP 训练
        # torch.amp
        if args.auto_resume and len(args.resume) == 0:  # 如果启用了 auto_resume 且没有手动指定 resume 路径，会自动在输出目录下查找最新的 checkpoint 文件（如 checkpoint-10.pth），并设置为 resume 路径
            import glob
            all_checkpoints = glob.glob(os.path.join(output_dir, 'checkpoint-*.pth'))
            latest_ckpt = -1
            for ckpt in all_checkpoints:
                t = ckpt.split('-')[-1].split('.')[0]
                if t.isdigit():
                    latest_ckpt = max(int(t), latest_ckpt)  # 找到最大的 epoch 号
            if latest_ckpt >= 0:    # 如果找到了 checkpoint，就设置 args.resume 路径
                args.resume = os.path.join(output_dir, 'checkpoint-%d.pth' % latest_ckpt)
            print("Auto resume checkpoint: %s" % args.resume)
        
        if args.eval and len(args.resume) == 0:    # 如果是 eval 模式，且没有手动指定 resume 路径，则默认加载 output_dir 下的 checkpoint-best.pth
            print("Eval mode: set resume path to %s" % os.path.join(output_dir, 'checkpoint-best.pth'))
            args.resume = os.path.join(output_dir, 'checkpoint-best.pth')

        if args.resume: # 如果指定了 resume 路径或找到了该路径，就加载该路径的 checkpoint
            if args.resume.startswith('https'): # 如果 resume 路径是 http(s) 链接，则从远程下载权重。
                checkpoint = torch.hub.load_state_dict_from_url(
                    args.resume, map_location='cpu', check_hash=True)
            else:   # 否则从本地加载权重
                checkpoint = torch.load(args.resume, map_location='cpu')
                print("Successful Load ckpt from %s" % args.resume)
            interpolate_pos_embed(model_without_ddp, checkpoint['model'])
            model_without_ddp.load_state_dict(checkpoint['model'])  # 使用完整的模型加载模型权重
            print("Resume checkpoint %s" % args.resume)
            if 'optimizer' in checkpoint and 'epoch' in checkpoint: # 如果 checkpoint 中包含优化器和 epoch 信息，则继续加载这些信息
                optimizer.load_state_dict(checkpoint['optimizer'])  # 加载优化器状态
                if isinstance(checkpoint['epoch'], int):
                    args.start_epoch = checkpoint['epoch'] + 1  # 设置下一个 epoch
                else:
                    args.start_epoch = 1
                if hasattr(args, 'model_ema') and args.model_ema:   # 如果启用了 EMA 模型，则加载 EMA 模型权重
                    _load_checkpoint_for_ema(model_ema, checkpoint['model_ema'])
                if 'scaler' in checkpoint:  # 如果 checkpoint 中包含 scaler 信息，则加载 AMP scaler 状态
                    loss_scaler.load_state_dict(checkpoint['scaler'])
                print("With optim & sched!")
    else:   # 如果 loss_scaler 为 None，说明是使用 DeepSpeed 训练
        # deepspeed, only support '--auto_resume'.
        if args.auto_resume:    # DeepSpeed 只支持 auto_resume 模式，不支持手动指定 resume 路径
            import glob
            all_checkpoints = glob.glob(os.path.join(output_dir, 'checkpoint-*'))
            latest_ckpt = -1
            for ckpt in all_checkpoints:
                t = ckpt.split('-')[-1].split('.')[0]
                if t.isdigit():
                    latest_ckpt = max(int(t), latest_ckpt)
            if latest_ckpt >= 0:
                args.resume = os.path.join(output_dir, 'checkpoint-%d' % latest_ckpt)
                print("Auto resume checkpoint: %d" % latest_ckpt)
                _, client_states = model.load_checkpoint(args.output_dir, tag='checkpoint-%d' % latest_ckpt)    # 由 DeepSpeed 加载 checkpoint，client_states：一个字典，包含你在保存 checkpoint 时通过 client_state 传入的自定义信息（比如 epoch、args、EMA 权重等）
                args.start_epoch = client_states['epoch'] + 1   # 设置下一个 epoch
                if model_ema is not None:   # 如果启用了 EMA 模型，则加载 EMA 模型权重
                    if args.model_ema:
                        _load_checkpoint_for_ema(model_ema, client_states['model_ema'])


# The implementation code is modified from DeiT (https://github.com/facebookresearch/deit.git)
def load_model_and_may_interpolate(ckpt_path, model, model_key, model_prefix, is_eval=False):
    if ckpt_path.startswith('https'):
        checkpoint = torch.hub.load_state_dict_from_url(
            ckpt_path, map_location='cpu', check_hash=True) # 这是 PyTorch 提供的工具函数，可以直接从网络地址（如 GitHub、服务器等）下载模型权重文件（通常是 .pth 或 .pt），并自动加载为 state_dict（参数字典）；ckpt_path：权重文件的下载链接（URL）；map_location='cpu'：下载后把权重加载到 CPU 内存（而不是 GPU）；check_hash=True：下载时会校验文件哈希值，确保文件完整性和正确性
    else:
        checkpoint = torch.load(ckpt_path, map_location='cpu')

    print("Load ckpt from %s" % ckpt_path)
    checkpoint_model = None
    for model_key in model_key.split('|'):
        if model_key in checkpoint:
            checkpoint_model = checkpoint[model_key]
            print("Load state_dict by model_key = %s" % model_key)
            break
    
    if checkpoint_model is None:
        checkpoint_model = checkpoint

    checkpoint_model = {k.replace("module.backbone.", "model.").replace("backbone.", "model."):v for k,v in checkpoint_model.items()}
    
    state_dict = model.state_dict()
    for k in ['head.weight', 'head.bias']:  # 如果预训练权重 checkpoint_model 里有分类头的权重和偏置参数
        if k in checkpoint_model and checkpoint_model[k].shape != state_dict[k].shape:  # 如果预训练权重 checkpoint_model 里有这两个参数，并且它们的 shape（维度）和当前模型的 state_dict 不一致，删除这两个 key，不再尝试加载它们
            print(f"Removing key {k} from pretrained checkpoint")
            del checkpoint_model[k]
    
    # interpolate position embedding
    for pos_embed_key in ("model.pos_embed",):  # 定位到位置嵌入（positional embedding）参数，后续会对其做 shape 检查和插值处理，以适配不同输入尺寸的模型
        if pos_embed_key in checkpoint_model:
            pos_embed_checkpoint = checkpoint_model[pos_embed_key]  # [1, N, C]
            embedding_size = pos_embed_checkpoint.shape[-1] # 位置嵌入的每个 token 的编码维度
            num_patches = model.model.patch_embed.num_patches   # 当前模型的 patch 数量（即输入图像被划分成多少个 patch）
            num_extra_tokens = getattr(model.model, "pos_embed").shape[-2] - num_patches    # 位置嵌入中的额外 token 数量（如 class token、distillation token 等），这些 token 的位置嵌入不会参与插值
            # height (== width) for the checkpoint position embedding
            orig_size = int((pos_embed_checkpoint.shape[-2] - num_extra_tokens) ** 0.5) # 预训练权重中的位置嵌入对应的 patch 数量，计算出其对应的原始图像尺寸的（不是当前的图片的尺寸）
            # height (== width) for the new position embedding
            new_size = int(num_patches ** 0.5)  # 当前模型的位置嵌入对应的 patch 数量，计算出其对应的当前图像尺寸的高度/宽度
            # class_token and dist_token are kept unchanged
            if orig_size != new_size:
                print("Position interpolate from %dx%d to %dx%d" % (orig_size, orig_size, new_size, new_size))
                extra_tokens = pos_embed_checkpoint[:, :num_extra_tokens]   # 先把位置嵌入中的额外 token（如 class token、distillation token 等）单独取出来，这些 token 的位置嵌入不会参与插值
                # only the position tokens are interpolated
                pos_tokens = pos_embed_checkpoint[:, num_extra_tokens:]  # 取出位置嵌入中的普通 patch tokens
                pos_tokens = pos_tokens.reshape(-1, orig_size, orig_size, embedding_size).permute(0, 3, 1, 2)   # 先 reshape 成 (1, H, W, C)，再 permute 成 (1, C, H, W)，以便后续用插值方法调整空间尺寸
                pos_tokens = torch.nn.functional.interpolate(
                    pos_tokens.float(), size=(new_size, new_size), mode='bicubic', align_corners=False).half()  # 使用双三次插值（bicubic）方法，把位置嵌入的空间尺寸从原始的 orig_size 调整到新的 new_size
                pos_tokens = pos_tokens.permute(0, 2, 3, 1).flatten(1, 2)   # 再把插值后的 pos_tokens，先 permute 回 (1, H, W, C)，再 flatten 成 (1, N, C) 的形状
                new_pos_embed = torch.cat((extra_tokens, pos_tokens), dim=1)    # 把之前单独取出的额外 token 拼接回来，形成新的位置嵌入
                checkpoint_model[pos_embed_key] = new_pos_embed # 把插值后的新位置嵌入，放回 checkpoint_model 字典中

    load_state_dict(model, checkpoint_model, prefix=model_prefix)   # 调用自定义的 load_state_dict 函数，加载预训练权重到模型中（会自动忽略不匹配的 key）


def create_ds_config(args):
    args.deepspeed_config = os.path.join(args.output_dir, "deepspeed_config.json")
    with open(args.deepspeed_config, mode="w") as writer:
        ds_config = {
            "train_batch_size": args.batch_size * args.update_freq * get_world_size(),
            "train_micro_batch_size_per_gpu": args.batch_size,
            "steps_per_print": 1000,
            "optimizer": {
                "type": "Adam",
                "adam_w_mode": True,
                "params": {
                    "lr": args.lr,
                    "weight_decay": args.weight_decay,
                    "bias_correction": True,
                    "betas": [
                        args.opt_betas[0],
                        args.opt_betas[1]
                    ],
                    "eps": args.opt_eps
                }
            },
            "fp16": {
                "enabled": True,
                "loss_scale": 0,
                "initial_scale_power": getattr(args, "initial_scale_power", 12),
                "loss_scale_window": 1000,
                "hysteresis": 2,
                "min_loss_scale": 1
            },
            "amp": {
                "enabled": False,
                "opt_level": "O2"
            }
        }

        if args.clip_grad is not None:
            ds_config.update({'gradient_clipping': args.clip_grad})

        if args.zero_stage == 1:
            ds_config.update({"zero_optimization": {"stage": args.zero_stage, "reduce_bucket_size": 5e8}})
        elif args.zero_stage > 1:
            raise NotImplementedError()

        writer.write(json.dumps(ds_config, indent=2))


def merge_batch_tensors_by_dict_key(batch): # 在 batch 维度（第0维）拼接，不是序列维度
    batch_tensors = {}
    for tensor_key in batch[0]: # 一个 batch，通常是一个列表，每个元素是一个样本的字典（如 {image: ..., label: ...}）
        if isinstance(batch[0][tensor_key], torch.Tensor):  # 如果该 key 对应的是张量（torch.Tensor），则用 torch.stack 沿新维度拼成一个 batch 张量
            batch_tensors[tensor_key] = torch.stack([d[tensor_key] for d in batch])
        elif 'label' in tensor_key: # 如果 key 包含 'label' 字样，则用 torch.tensor(..., dtype=torch.long) 合并为长整型张量（适合分类标签）
            batch_tensors[tensor_key] = torch.tensor([d[tensor_key] for d in batch], dtype=torch.long)
        else:   # 其他情况则合并为浮点型张量（torch.float）
            batch_tensors[tensor_key] = torch.tensor([d[tensor_key] for d in batch], dtype=torch.float)
    return batch_tensors    # 最终返回一个字典，每个 key 都是一个批量张量


def pad_tensors(imgs, coords):
    # ------------------------------------------------------------------------------------------
    # References:
    # mae: https://github.com/facebookresearch/mae/tree/main
    # ------------------------------------------------------------------------------------------
    max_len = max([t.size(0) for t in imgs])  # get the maximum length
    padded_tensors = []  # list to store all padded tensors
    padded_coords = []  # list to store all padded coords
    masks = []  # list to store all masks
    for i in range(len(imgs)):
        # tensor: [L, d]
        tensor = imgs[i]
        # coords: [L, 2]
        coord = coords[i]
        N_i = tensor.size(0)  # get the original length
        # create a new tensor of shape (max_len, d) filled with zeros
        padded_tensor = torch.zeros(max_len, tensor.size(1))
        padded_coord = torch.zeros(max_len, 2)
        # create a new tensor of shape (max_len) filled with zeros for mask
        mask = torch.zeros(max_len)
        # place the original tensor into the padded tensor
        padded_tensor[:N_i] = tensor    # 将原始张量放入填充张量中
        padded_coord[:N_i] = coord  # 将原始坐标放入填充坐标中
        # the mask is filled with ones at the same indices as the original tensor
        mask[:N_i] = torch.ones(N_i)
        padded_tensors.append(padded_tensor)
        padded_coords.append(padded_coord)
        masks.append(mask)

    # concatenate all tensors along the 0th dimension
    padded_tensors = torch.stack(padded_tensors)
    padded_coords = torch.stack(padded_coords)
    masks = torch.stack(masks)
    # convert masks to bool type
    masks = masks.bool()
    return padded_tensors, padded_coords, masks


def slide_collate_fn(samples):
    '''Separate the inputs and targets into separate lists
    Return value {image: [N, L, 256, 384], pad_mask: [N, L]}'''
    image_list = [s['image'] for s in samples]
    img_len_list = [s['image'].size(0) for s in samples]
    coord_list = [s['coord'] for s in samples]
    label_list = [s['label'] for s in samples]
    slide_id_list = [s['slide_id'] for s in samples]
    labels = torch.stack(label_list)
    pad_imgs, pad_coords, pad_mask = pad_tensors(image_list, coord_list)
    
    data_dict = {'image': pad_imgs, 
            'img_len': img_len_list,
            'coord': pad_coords,
            'slide_id': slide_id_list,
            'pad_mask': pad_mask,
            'label': labels}
    return data_dict


def get_loss_scale_for_deepspeed(model):
    optimizer = model.optimizer
    loss_scale = None
    if hasattr(optimizer, 'loss_scale'):
        loss_scale = optimizer.loss_scale
    elif hasattr(optimizer, 'cur_scale'):
        loss_scale = optimizer.cur_scale
    return loss_scale


class GatherLayer(torch.autograd.Function):
    """
    Gather tensors from all workers with support for backward propagation:
    This implementation does not cut the gradients as torch.distributed.all_gather does.
    """
    @staticmethod
    def forward(ctx, x):
        output = [torch.zeros_like(x) for _ in range(dist.get_world_size())]    # 创建一个列表，包含与 x 形状相同的零张量，数量等于分布式环境中的进程数（GPU 数）
        dist.all_gather(output, x)  # 用 dist.all_gather 收集所有卡上的 x，每张卡都得到所有卡的张量副本
        return tuple(output)    # 所有卡的张量组成的元组
    @staticmethod
    def backward(ctx, *grads):
        all_gradients = torch.stack(grads)  # 把所有卡的梯度堆叠起来，形成一个新的张量
        dist.all_reduce(all_gradients)  # 然后用 dist.all_reduce 做梯度同步
        return all_gradients[dist.get_rank()]
    

def gather_features(
        features,
):  # 这个函数设计就是为序列并行（seq_parallel）场景服务的，普通的数据并行（每卡处理不同样本）一般不需要这样拼接
    gathered_features = GatherLayer.apply(features)   # 使用自定义的 GatherLayer，在前向传播时收集所有进程（GPU）上的 features 张量，并在反向传播时正确同步梯度
    all_features = torch.cat(gathered_features, dim=1)    # 把每个进程上的特征在序列维度（如 patch token 维度）拼接，得到全局完整序列

    return all_features


def write_result_to_jsonl(test_stats, result_file):
    with open(result_file, mode="w", encoding="utf-8") as writer:
        writer.write(json.dumps(test_stats, indent=None))


def read_result_from_jsonl(result_file):
    with open(result_file, mode="r", encoding="utf-8") as reader:
        return json.load(reader)
    

# divide continuous time scale into k discrete bins in total,  T_cont \in {[0, a_1), [a_1, a_2), ...., [a_(k-1), inf)}
# Y = T_discrete is the discrete event time:
# Y = -1 if T_cont \in (-inf, 0), Y = 0 if T_cont \in [0, a_1),  Y = 1 if T_cont in [a_1, a_2), ..., Y = k-1 if T_cont in [a_(k-1), inf)
# discrete hazards: discrete probability of h(t) = P(Y=t | Y>=t, X),  t = -1,0,1,2,...,k
# S: survival function: P(Y > t | X)
# all patients are alive from (-inf, 0) by definition, so P(Y=-1) = 0
# h(-1) = 0 ---> do not need to model
# S(-1) = P(Y > -1 | X) = 1 ----> do not need to model
'''
Summary: neural network is hazard probability function, h(t) for t = 0,1,2,...,k-1
corresponding Y = 0,1, ..., k-1. h(t) represents the probability that patient dies in [0, a_1), [a_1, a_2), ..., [a_(k-1), inf]
'''
def nll_loss(hazards, S, Y, c, alpha=0.4, eps=1e-7):
    batch_size = len(Y)
    Y = Y.view(batch_size, 1) # ground truth bin, 1,2,...,k
    c = c.view(batch_size, 1).float() #censorship status, 0 or 1
    if S is None:
        S = torch.cumprod(1 - hazards, dim=1) # surival is cumulative product of 1 - hazards
    # without padding, S(0) = S[0], h(0) = h[0]
    S_padded = torch.cat([torch.ones_like(c), S], 1) #S(-1) = 0, all patients are alive from (-inf, 0) by definition
    # after padding, S(0) = S[1], S(1) = S[2], etc, h(0) = h[0]
    #h[y] = h(1)
    #S[1] = S(1)
    uncensored_loss = -(1 - c) * (torch.log(torch.gather(S_padded, 1, Y).clamp(min=eps)) + torch.log(torch.gather(hazards, 1, Y).clamp(min=eps)))
    censored_loss = - c * torch.log(torch.gather(S_padded, 1, Y+1).clamp(min=eps))
    neg_l = censored_loss + uncensored_loss
    loss = (1-alpha) * neg_l + alpha * uncensored_loss
    loss = loss.mean()
    return loss


class NLLSurvLoss(object):
    def __init__(self, alpha=0.15):
        self.alpha = alpha

    def __call__(self, hazards, S, Y, c, alpha=None):
        if alpha is None:
            return nll_loss(hazards, S, Y, c, alpha=self.alpha)
        else:
            return nll_loss(hazards, S, Y, c, alpha=alpha)
