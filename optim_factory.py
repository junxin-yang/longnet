# --------------------------------------------------------
# Image as a Foreign Language: BEiT Pretraining for Vision and Vision-Language Tasks (https://arxiv.org/abs/2208.10442)
# Github source: https://github.com/microsoft/unilm/tree/master/beit3
# Copyright (c) 2023 Microsoft
# Licensed under The MIT License [see LICENSE for details]
# --------------------------------------------------------'

from torch import optim as optim
from timm.optim.lookahead import Lookahead

import json


def get_num_layer_for_vit(var_name, num_max_layer):
    if "embed" in var_name:
        return 0
    elif var_name in (
        "cls_token", "mask_token", "pos_embed", "model.pos_embed", "language_pos_embed", 
        "word_embeddings.weight", "vision_cls_token", "vision_pos_embed"
    ):
        return 0
    elif var_name.startswith("patch_embed"):
        return 0
    elif var_name.startswith("rel_pos_bias"):
        return num_max_layer - 1
    elif "layers." in var_name:
        layer_id = int(var_name.split('layers.')[1].split('.')[0])
        return layer_id + 1
    else:
        return num_max_layer - 1


def get_is_head_flag_for_vit(var_name, num_max_layer):
    if var_name.startswith("head"):
        return 1
    # elif var_name.startswith("pooler"):
    #     return 1
    else:
        return 0


class LayerDecayValueAssigner(object):
    def __init__(self, values, scale_handler=None):
        self.scale_handler = scale_handler or get_num_layer_for_vit
        self.values = values

    def get_scale(self, layer_id):
        return self.values[layer_id]

    def get_layer_id(self, var_name):
        return self.scale_handler(var_name, len(self.values))


# The implementation code is modified from Timm (https://github.com/huggingface/pytorch-image-models/tree/main/timm
def get_parameter_groups(model, weight_decay=1e-5, skip_list=(), get_num_layer=None, get_layer_scale=None):
    parameter_group_names = {}  # 参数组名称字典（键名必须按照要求进行命名）
    parameter_group_vars = {}   # 参数组变量字典

    for name, param in model.named_parameters():    # 遍历模型的所有参数
        if not param.requires_grad: # 如果参数不需要梯度更新
            continue  # frozen weights
        if len(param.shape) == 1 or name.endswith(".bias") or name in skip_list:    # 如果参数是一维的，或者是偏置参数，或者在跳过列表中
            group_name = "no_decay" # 则归为不进行权重衰减的组
            this_weight_decay = 0.  # 不进行权重衰减
        else:
            group_name = "decay"    # 否则归为进行权重衰减的组
            this_weight_decay = weight_decay    # 使用指定的权重衰减系数
        if get_num_layer is not None:   # 如果提供了获取层编号的函数
            layer_id = get_num_layer(name)  # 获取当前参数所属的层编号
            group_name = "layer_%d_%s" % (layer_id, group_name) # 组名称中加入层编号，区分不同层的参数
        else:
            layer_id = None

        if group_name not in parameter_group_names: # 如果当前组名称还没有被创建
            if get_layer_scale is not None:  # 如果提供了获取层缩放因子的函数
                scale = get_layer_scale(layer_id)   # 获取当前层的学习率缩放因子
            else:
                scale = 1.  # 默认缩放因子为 1

            parameter_group_names[group_name] = {
                "weight_decay": this_weight_decay,
                "params": [],
                "lr_scale": scale
            }   # 初始化当前组的名称和属性
            parameter_group_vars[group_name] = {
                "weight_decay": this_weight_decay,
                "params": [],
                "lr_scale": scale
            }   # 初始化当前组的变量和属性

        parameter_group_vars[group_name]["params"].append(param)    # 将当前参数加入对应的组中
        parameter_group_names[group_name]["params"].append(name)
    print("Param groups = %s" % json.dumps(parameter_group_names, indent=2))    # 打印参数组信息，方便调试和查看参数分组情况
    return list(parameter_group_vars.values())  # 返回参数组的变量列表，用于优化器的参数传递 # 返回 [{"params": [...], "weight_decay": 0.05, "lr_scale": 1},{"params": [...], "weight_decay": 0, "lr_scale": 1}]


def create_optimizer(args, model, get_num_layer=None, get_layer_scale=None, filter_bias_and_bn=True, skip_list=None):
    opt_lower = args.opt.lower()    # 优化器名称小写形式
    weight_decay = args.weight_decay    # 权重衰减系数
    if weight_decay and filter_bias_and_bn: # 如果启用了权重衰减且需要过滤偏置和 BatchNorm 层
        skip = {}
        if skip_list is not None:   # 如果提供了跳过列表
            skip = skip_list
        elif hasattr(model, 'no_weight_decay'): # 如果模型有 no_weight_decay 方法
            skip = model.no_weight_decay()  # 获取模型中不需要进行权重衰减的参数列表
        parameters = get_parameter_groups(model, weight_decay, skip, get_num_layer, get_layer_scale)    # 获取参数组，分别设置不同的权重衰减
        weight_decay = 0.
    else:
        parameters = model.parameters()  # 否则直接使用模型的所有参数

    opt_args = dict(lr=args.lr, weight_decay=weight_decay)  # 基础优化器参数，包括学习率和权重衰减
    if hasattr(args, 'opt_eps') and args.opt_eps is not None:   # 如果指定了优化器的 epsilon 参数
        opt_args['eps'] = args.opt_eps  # 将其加入优化器参数中
    if hasattr(args, 'opt_betas') and args.opt_betas is not None:   # 如果指定了优化器的 betas 参数
        opt_args['betas'] = args.opt_betas  # 将其加入优化器参数中

    opt_split = opt_lower.split('_')    # 支持复合优化器名称，如 lookahead_adamw，会被拆分为 ['lookahead', 'adamw']
    opt_lower = opt_split[-1]   # 获取实际的优化器名称
    if opt_lower == 'adamw':    # AdamW 优化器
        optimizer = optim.AdamW(parameters, **opt_args) # 创建 AdamW 优化器实例
    else:
        raise ValueError("Invalid optimizer")   # 如果优化器名称不支持，则抛出异常，目前仅支持 AdamW

    if len(opt_split) > 1:  # 如果是复合优化器
        if opt_split[0] == 'lookahead':   # 使用 Lookahead 包装基础优化器
            optimizer = Lookahead(optimizer)    # 创建 Lookahead 优化器实例，包装在基础优化器之上

    return optimizer
