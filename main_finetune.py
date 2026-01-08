# --------------------------------------------------------
# Image as a Foreign Language: BEiT Pretraining for Vision and Vision-Language Tasks (https://arxiv.org/abs/2208.10442)
# Github source: https://github.com/microsoft/unilm/tree/master/beit3
# Copyright (c) 2023 Microsoft
# Licensed under The MIT License [see LICENSE for details]
# --------------------------------------------------------'

import argparse
import datetime
import numpy as np
import time
import torch
import torch.backends.cudnn as cudnn
import json
import os

from pathlib import Path

# from timm.models import create_model
from modeling_finetune import create_model
from timm.utils import ModelEma
from optim_factory import create_optimizer, get_parameter_groups, \
    LayerDecayValueAssigner

from engine_for_finetuning import train_one_epoch, get_handler, evaluate
from dataset import create_downstream_dataset
from utils import NativeScalerWithGradNormCount as NativeScaler
import utils
import random


def get_args():
    parser = argparse.ArgumentParser('slide_encoder fine-tuning and evaluation script', add_help=False)

    # Model parameters
    parser.add_argument('--model', default='slide_encoder_subtyping', type=str, metavar='MODEL',
                        help='Name of model to train')
    parser.add_argument('--task', type=str, required=True, 
                        choices=['camelyon16_binary', 'tcga_brca_binary', 'tcga_nsclc_binary'], 
                        help='Name of task to fine-tuning')
    parser.add_argument('--k_fold', type=int, default=0)

    parser.add_argument('--drop_path', type=float, default=0.1, metavar='PCT',
                        help='Drop path rate (default: 0.1)')

    parser.add_argument('--checkpoint_activations', action='store_true', default=False, 
                        help='Enable checkpointing to save your memory.')
    
    parser.add_argument('--seq_parallel', action='store_true', default=False, 
                        help='Enable sequence parallel.')

    # Optimizer parameters
    parser.add_argument('--opt', default='adamw', type=str, metavar='OPTIMIZER',
                        help='Optimizer (default: "adamw"')
    parser.add_argument('--opt_eps', default=1e-8, type=float, metavar='EPSILON',
                        help='Optimizer Epsilon (default: 1e-8)')
    parser.add_argument('--opt_betas', default=[0.9, 0.999], type=float, nargs='+', metavar='BETA',
                        help='Optimizer Betas (default: 0.9, 0.999, use opt default)')
    parser.add_argument('--clip_grad', type=float, default=None, metavar='NORM',
                        help='Clip gradient norm (default: None, no clipping)')
    parser.add_argument('--weight_decay', type=float, default=0.05,
                        help='weight decay (default: 0.05)')

    parser.add_argument('--lr', type=float, default=5e-4, metavar='LR',
                        help='learning rate (default: 5e-4)')
    parser.add_argument('--layer_decay', type=float, default=0.9)

    parser.add_argument('--warmup_lr', type=float, default=1e-6, metavar='LR',
                        help='warmup learning rate (default: 1e-6)')
    parser.add_argument('--min_lr', type=float, default=1e-6, metavar='LR',
                        help='lower lr bound for cyclic schedulers that hit 0 (1e-6)')
    parser.add_argument('--warmup_epochs', type=int, default=1, metavar='N',
                        help='epochs to warmup LR, if scheduler supports')
    parser.add_argument('--warmup_steps', type=int, default=-1, metavar='N',
                        help='num of steps to warmup LR, will overload warmup_epochs if set > 0')

    parser.add_argument('--batch_size', default=1, type=int)
    parser.add_argument('--eval_batch_size', default=None, type=int)
    parser.add_argument('--epochs', default=10, type=int)
    parser.add_argument('--update_freq', default=2, type=int)
    parser.add_argument('--save_ckpt_freq', default=5, type=int)

    # Augmentation parameters
    parser.add_argument('--randaug', action='store_true', default=False)
    parser.add_argument('--cached_randaug', action='store_true', default=False, help='Using cached augmented images for sequence parallel')
    parser.add_argument('--train_interpolation', type=str, default='bicubic',
                        help='Training interpolation (random, bilinear, bicubic default: "bicubic")')

    # Finetuning params
    parser.add_argument('--finetune', default='',
                        help='finetune from checkpoint')
    parser.add_argument('--model_key', default='model|module', type=str)
    parser.add_argument('--model_prefix', default='', type=str)

    # Dataset parameters
    parser.add_argument('--data_path', default='', type=str,
                        help='index path')
    parser.add_argument('--image_dir', default='', type=str,
                        help='slide images path')

    parser.add_argument('--output_dir', default='',
                        help='path where to save, empty for no saving')
    parser.add_argument('--log_dir', default=None,
                        help='path where to tensorboard log')
    parser.add_argument('--device', default='cuda',
                        help='device to use for training / testing')
    parser.add_argument('--seed', default=0, type=int)
    parser.add_argument('--resume', default='',
                        help='resume from checkpoint')
    parser.add_argument('--auto_resume', action='store_true')
    parser.add_argument('--no_auto_resume', action='store_false', dest='auto_resume')
    parser.set_defaults(auto_resume=True)

    parser.add_argument('--save_ckpt', action='store_true')
    parser.add_argument('--no_save_ckpt', action='store_false', dest='save_ckpt')
    parser.set_defaults(save_ckpt=True)

    parser.add_argument('--start_epoch', default=0, type=int, metavar='N',
                        help='start epoch')
    parser.add_argument('--eval', action='store_true',
                        help='Perform evaluation only')
    parser.add_argument('--num_workers', default=10, type=int)
    parser.add_argument('--pin_mem', action='store_true',
                        help='Pin CPU memory in DataLoader for more efficient (sometimes) transfer to GPU.')
    parser.add_argument('--no_pin_mem', action='store_false', dest='pin_mem')
    parser.set_defaults(pin_mem=True)

    # distributed training parameters
    parser.add_argument('--world_size', default=1, type=int,
                        help='number of distributed processes')
    parser.add_argument('--local_rank', '--local-rank', default=-1, type=int)
    parser.add_argument('--dist_on_itp', action='store_true')
    parser.add_argument('--dist_url', default='env://',
                        help='url used to set up distributed training')

    # label smoothing
    parser.add_argument('--label_smoothing', type=float, default=0.1)

    # deepspeed parameters
    parser.add_argument('--enable_deepspeed', action='store_true', default=False)
    parser.add_argument('--initial_scale_power', type=int, default=16)
    parser.add_argument('--zero_stage', default=0, type=int,
                        help='ZeRO optimizer stage (default: 0)')

    parser.add_argument('--in_chans', default=1024, type=int,
                        help='Input channels of slide encoder features')
    parser.add_argument('--encoder_embed_dim', default=768, type=int,
                        help='Encoder embedding dimension')
    parser.add_argument('--encoder_attention_heads', default=16, type=int,
                        help='Encoder attention heads')
    parser.add_argument('--encoder_layers', default=12, type=int,
                        help='Number of layers in encoder')
    parser.add_argument('--global_pool', action='store_true',
                        help='Use global pooling in the encoder')
    parser.add_argument('--mlp_ratio', default=4., type=float,
                        help='Encoder MLP ratio')
    parser.add_argument('--flash_attention', action='store_true', default=False,
                        help='Use flash attention to speed up training and reduce memory usage.')
    parser.add_argument('--segment_length', default=1024, type=int,
                        help='Segment length for LongNet attention')
    parser.add_argument('--dilated_ratio', default=2, type=int,
                        help='Dilation ratio for LongNet attention')
    parser.add_argument('--use_head_offsets', action='store_true', default=False,
                        help='Use head offsets in LongNet attention.')
    parser.add_argument('--num_classes', default=2, type=int,
                        help='Number of classes for classification task.')

    known_args, _ = parser.parse_known_args()

    if known_args.enable_deepspeed:
        try:
            import deepspeed
            from deepspeed import DeepSpeedConfig
            parser = deepspeed.add_config_arguments(parser)
            ds_init = deepspeed.initialize
        except:
            print("Please 'pip install deepspeed==0.4.0'")
            exit(0)
    else:
        ds_init = None

    return parser.parse_args(), ds_init


def main(args, ds_init):
    utils.init_distributed_mode(args)

    if ds_init is not None:
        utils.create_ds_config(args)

    print(args)
    device = torch.device(args.device)

    # fix the seed for reproducibility
    seed = args.seed + utils.get_rank()
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)

    cudnn.benchmark = True

    if utils.get_rank() == 0 and args.log_dir is not None:
        os.makedirs(args.log_dir, exist_ok=True)
        log_writer = utils.TensorboardLogger(log_dir=args.log_dir)
    else:
        log_writer = None
    
    data_loader_train, data_loader_val = create_downstream_dataset(args)

    model_config = args.model
    print("model_config = %s" % model_config)

    model = create_model(pretrained=args.finetune, 
                        model_arch=model_config, 
                        num_classes=args.num_classes,
                        in_chans=args.in_chans,
                        embed_dim=args.encoder_embed_dim,
                        depth=args.encoder_layers,
                        drop_rate=args.drop_path,
                        num_heads=args.encoder_attention_heads,
                        mlp_ratio=args.mlp_ratio,
                        flash_attention=args.flash_attention,
                        segment_length=args.segment_length,
                        dilated_ratio=args.dilated_ratio,
                        global_pooling=args.global_pool,
                        use_head_offsets=args.use_head_offsets,
                        use_checkpoint=args.checkpoint_activations,)

    model.to(args.device)

    model_without_ddp = model   # 保存一个“未被 DDP（DistributedDataParallel）封装的模型引用”，方便后续在分布式训练和单卡训练下统一处理模型参数、保存和加载
    n_parameters = sum(p.numel() for p in model.parameters() if p.requires_grad)    # 计算模型的可训练参数总量（即 requires_grad=True 的参数数量之和）

    print("Model = %s" % str(model_without_ddp))
    print('number of params:', n_parameters)

    if args.seq_parallel:
        total_batch_size = args.batch_size * args.update_freq   # 每个 GPU（卡）的实际 batch size（累积 batch size）
        num_training_steps_per_epoch = len(data_loader_train) // args.update_freq   # 每个 epoch 实际的参数更新步数。len(data_loader_train)：训练集一共多少个 batch，args.update_freq：梯度累积步数（即每 update_freq 个 batch 才更新一次参数）
        if args.update_freq > 1 and len(data_loader_train) % args.update_freq != 0: # 如果不能整除，则最后还会有一次不满 update_freq 的参数更新
            num_training_steps_per_epoch += 1
    else:
        total_batch_size = args.batch_size * args.update_freq * utils.get_world_size()  # 总 batch size = 每卡 batch size × 梯度累计步数 × 总卡数，utils.get_world_size()：分布式训练时的总进程数（即总 GPU 数）
        num_training_steps_per_epoch = len(data_loader_train)   # 每个 epoch 实际的参数更新步数。len(data_loader_train)：训练集一共多少个 batch
    print("LR = %.8f" % args.lr)
    print("Batch size = %d" % total_batch_size)
    print("Update frequent = %d" % args.update_freq)
    print("Number of training examples = %d" % len(data_loader_train.dataset))
    print("Number of training training per epoch = %d" % num_training_steps_per_epoch)

    num_layers = model_without_ddp.get_num_layers() # 获取模型的总层数，用于后续的分层学习率设置
    if args.layer_decay < 1.0:  # 模型不同层使用不同的学习率，越靠近输入的层学习率越小，越靠近输出的层学习率越大
        lrs = list(args.layer_decay ** (num_layers + 1 - i) for i in range(num_layers + 2)) # 生成一个列表，表示每一层的学习率缩放因子。层数越大（越靠近输出），缩放因子越大，学习率越大。
        assigner = LayerDecayValueAssigner(lrs) # 创建一个分层学习率分配器，用于后续给每一层分配不同的学习率
    else:
        assigner = None

    if assigner is not None:
        print("Assigned values = %s" % str(assigner.values))    # 如果启用了 assigner，会打印每一层分配到的学习率缩放因子

    skip_weight_decay_list = model.no_weight_decay()    # 获取模型中不需要进行权重衰减（weight decay）的参数列表，通常包括 LayerNorm 层、偏置参数等

    if args.distributed:    # 判断当前是否处于分布式训练模式
        torch.distributed.barrier() # 在分布式训练中，确保所有进程在此处同步，等待所有进程都到达此点后再继续执行，防止某些进程过快或过慢导致不同步的问题
    if args.enable_deepspeed:   # 判断是否启用 DeepSpeed（高效大模型训练库）
        loss_scaler = None  # DeepSpeed 内部会自动处理混合精度和梯度缩放，不需要手动设置 loss_scaler，后面在训练的过程中通过loss_scaler即可判断这里面是否使用了DeepSpeed
        optimizer_params = get_parameter_groups(
            model, args.weight_decay, skip_weight_decay_list,
            assigner.get_layer_id if assigner is not None else None,
            assigner.get_scale if assigner is not None else None)   # 根据模型结构、权重衰减、分层学习率等，生成优化器参数组（支持不同层不同学习率、跳过某些参数的 weight decay）
        model, optimizer, _, _ = ds_init(
            args=args, model=model, model_parameters=optimizer_params,
            dist_init_required=not args.distributed,
        )   # 使用 DeepSpeed 初始化模型和优化器，传入模型参数组，返回封装后的 DeepSpeed 模型和优化器

        print("model.gradient_accumulation_steps() = %d" % model.gradient_accumulation_steps())
        assert model.gradient_accumulation_steps() == args.update_freq
    else:
        if args.distributed:
            model = torch.nn.parallel.DistributedDataParallel(model, device_ids=[args.gpu], find_unused_parameters=False)    # 将模型封装为分布式数据并行（DDP）模型，并加载到指定的 GPU 上，device_ids=[args.gpu]：指定当前进程使用哪一张 GPU（通常每个进程对应一张 GPU）
            model._set_static_graph()
            model_without_ddp = model.module
            print("Using DistributedDataParallel with %d GPUs" % torch.distributed.get_world_size())

        optimizer = create_optimizer(
            args, model_without_ddp, skip_list=skip_weight_decay_list,
            get_num_layer=assigner.get_layer_id if assigner is not None else None, 
            get_layer_scale=assigner.get_scale if assigner is not None else None)
        loss_scaler = NativeScaler()    # 初始化混合精度训练的损失缩放器，用于防止在 float16（半精度）训练时梯度下溢，提高训练稳定性和效率

    lr_schedule_values = utils.cosine_scheduler(
        args.lr, args.min_lr, args.epochs, num_training_steps_per_epoch,
        start_warmup_value=args.warmup_lr, warmup_epochs=args.warmup_epochs, warmup_steps=args.warmup_steps,
    )   # 学习率调度表，采用的是余弦退火调度策略，并支持预热，会生成一个长度为总训练步数（epochs × steps_per_epoch）的学习率列表，每一步训练都能查到当前应该用的学习率

    utils.auto_load_model(
        args=args, model=model, model_without_ddp=model_without_ddp,
        optimizer=optimizer, loss_scaler=loss_scaler)  # 自动判断是否需要从已有的 checkpoint 文件中恢复模型参数、优化器状态、混合精度缩放器状态、EMA模型状态等。支持单卡和分布式（DDP）场景

    task_handler = get_handler(args)

    if args.eval:
        data_loader_test = create_downstream_dataset(args, is_eval=True)
        if args.task in ['camelyon16_binary', 'camelyon16_multiclass', 'tcga_brca_binary', 'tcga_nsclc_binary']:
            ext_test_stats, task_key = evaluate(data_loader_test, model, device, task_handler)  # 评估函数，返回一个字典，包含各种评估指标（如准确率、AUC等），以及一个字符串，表示主要评估指标的键名
            print(f"Accuracy of the network on the {len(data_loader_test.dataset)} test images: {ext_test_stats[task_key]:.3f}%")
            exit(0)
        else:
            raise NotImplementedError()

    print(f"Start training for {args.epochs} epochs")
    start_time = time.time()

    max_accuracy = 0.0
    for epoch in range(args.start_epoch, args.epochs):
        os.environ['cur_epoch'] = str(epoch)
        if args.distributed and not args.seq_parallel:
            data_loader_train.sampler.set_epoch(epoch)  # 在分布式数据并行训练（DDP）且未启用序列并行时，为每个 epoch 设置数据采样的随机种子
        if log_writer is not None:
            log_writer.set_step(epoch * num_training_steps_per_epoch * args.update_freq)
        train_stats = train_one_epoch(
            model, data_loader_train, optimizer, device, task_handler, epoch, 
            epoch * num_training_steps_per_epoch, lr_schedule_values, loss_scaler, 
            args.clip_grad, args.update_freq, log_writer
        )
        # if args.output_dir and args.save_ckpt and (not utils.is_dist_avail_and_initialized() or utils.is_main_process()):
        #     if (epoch + 1) % args.save_ckpt_freq == 0 or epoch + 1 == args.epochs:  # 每隔 save_ckpt_freq 轮保存一次模型，或者在最后一轮也保存一次
        #         utils.save_model(
        #             args=args, model=model, model_without_ddp=model_without_ddp, optimizer=optimizer,
        #             loss_scaler=loss_scaler, epoch=epoch, model_ema=model_ema)  # 保存模型函数，保存当前模型参数、优化器状态、混合精度缩放器状态、EMA模型状态等到指定路径，文件名包含当前 epoch 号

        if data_loader_val is not None:
            val_stats, task_key = evaluate(data_loader_val, model, device, task_handler)    # 评估函数，返回一个字典，包含各种评估指标（如准确率、AUC等），以及一个字符串，表示主要评估指标的键名

            print(f"Performance of the network on the {len(data_loader_val.dataset)} val images: {val_stats[task_key]:.1f}")
            if max_accuracy < val_stats[task_key]:  # 如果当前评估指标优于历史最高，则更新最高记录，并保存当前模型为“最佳模型”
                max_accuracy = val_stats[task_key]  # 更新最高准确率
                if args.output_dir and args.save_ckpt and not args.eval:
                    utils.save_model(
                        args=args, model=model, model_without_ddp=model_without_ddp, optimizer=optimizer,
                        loss_scaler=loss_scaler, epoch="best") # 保存当前模型为“最佳模型”，文件名中包含 "best"

            print(f'Max performance: {max_accuracy:.5f}')
            if log_writer is not None:
                log_writer.update(acc=val_stats[task_key], head="perf", step=epoch) # 记录当前 epoch 的评估指标到 TensorBoard
                for k, v in val_stats.items():
                    if k.startswith("acc_cls_"):
                        log_writer.update(**{k: v}, head="perf", step=epoch)

            log_stats = {**{f'train_{k}': v for k, v in train_stats.items()},
                        **{f'val_{k}': v for k, v in val_stats.items()},
                        'epoch': epoch,
                        'n_parameters': n_parameters}   # 记录训练和评估的统计指标，以及当前 epoch 号和模型参数量，方便后续分析和可视化
        else:
            log_stats = {**{f'train_{k}': v for k, v in train_stats.items()},
                         'epoch': epoch,
                         'n_parameters': n_parameters}  # 如果没有验证集，则只记录训练统计指标

        if args.output_dir and (not utils.is_dist_avail_and_initialized() or utils.is_main_process()): # 只有主进程负责保存日志，避免多进程重复写文件
            # if log_writer is not None:
            #     log_writer.flush()  # 刷新 TensorBoard 日志，确保所有记录都写入磁盘
            with open(os.path.join(args.output_dir, "log.txt"), mode="a", encoding="utf-8") as f:
                f.write(json.dumps(log_stats) + "\n")   # 以追加模式写入日志文件，每行一个 JSON 格式的日志记录
    
    total_time = time.time() - start_time
    total_time_str = str(datetime.timedelta(seconds=int(total_time)))
    print('Training time {}'.format(total_time_str))

    args.eval = True
    utils.auto_load_model(
            args=args, model=model, model_without_ddp=model_without_ddp,
            optimizer=optimizer, loss_scaler=loss_scaler)  # 自动判断是否需要从已有的 checkpoint 文件中恢复模型参数、优化器状态、混合精度缩放器状态、EMA模型状态等。支持单卡和分布式（DDP）场景

    data_loader_test = create_downstream_dataset(args, is_eval=True)
    if args.task in ['camelyon16_binary', 'camelyon16_multiclass', 'tcga_brca_binary', 'tcga_nsclc_binary', 'imp_crc_multiclass']:
        ext_test_stats, task_key = evaluate(data_loader_test, model, device, task_handler)
        print(f"Accuracy of the network on the {len(data_loader_test.dataset)} test images: {ext_test_stats[task_key]:.3f}%")
        with open(os.path.join(args.output_dir, "log.txt"), mode="a", encoding="utf-8") as f:
            f.write(json.dumps(ext_test_stats) + "\n")

if __name__ == '__main__':
    opts, ds_init = get_args()  # 获取命令行参数和 DeepSpeed 初始化函数
    if opts.output_dir:
        Path(opts.output_dir).mkdir(parents=True, exist_ok=True)    # 创建输出目录（如果不存在）
    main(opts, ds_init)
