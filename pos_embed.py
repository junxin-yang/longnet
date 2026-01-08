# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
# --------------------------------------------------------
# References:
# timm: https://github.com/rwightman/pytorch-image-models/tree/master/timm
# DeiT: https://github.com/facebookresearch/deit
# MAE: https://github.com/facebookresearch/mae
# --------------------------------------------------------
#
# Portions Copyright Prov-GigaPath
# Original File: https://github.com/facebookresearch/mae
# --------------------------------------------------------
# Position embedding utils
# --------------------------------------------------------

import numpy as np

import torch


# --------------------------------------------------------
# 2D sine-cosine position embedding
# References:
# Transformer: https://github.com/tensorflow/models/blob/master/official/nlp/transformer/model_utils.py
# MoCo v3: https://github.com/facebookresearch/moco-v3
# --------------------------------------------------------
def get_2d_sincos_pos_embed(embed_dim, grid_size, cls_token=False): # 这种二维正弦-余弦位置编码会同时考虑图片数据的上下左右空间关联性，而不仅仅是单个方向，编码时，get_2d_sincos_pos_embed_from_grid 会分别对每个网格点的横向（w坐标）和纵向（h坐标）都进行编码，然后拼接起来，形成每个位置的最终编码。这样，每个 tile 的位置编码都包含了它在整个图片中的横向和纵向信息，模型可以同时感知上下和左右的空间关系
    """
    grid_size: int of the grid height and width
    return:
    pos_embed: [grid_size*grid_size, embed_dim] or [1+grid_size*grid_size, embed_dim] (w/ or w/o cls_token)
    """
    grid_h = np.arange(grid_size, dtype=np.float32) # (H,)
    grid_w = np.arange(grid_size, dtype=np.float32) # (W,)
    grid = np.meshgrid(grid_w, grid_h)  # here w goes first # 得到两个数组，分别是 (H, W) # grid[0]: 所有点的w坐标 (H, W)，grid[1]: 所有点的h坐标 (H, W)
    grid = np.stack(grid, axis=0)   # (2, H, W)

    grid = grid.reshape([2, 1, grid_size, grid_size])   # 在第二个维度上增加一个维度
    pos_embed = get_2d_sincos_pos_embed_from_grid(embed_dim, grid)  # 返回 (H*W, embed_dim)
    if cls_token:
        pos_embed = np.concatenate([np.zeros([1, embed_dim]), pos_embed], axis=0)   # (1+H*W, embed_dim)
    return pos_embed


def get_2d_sincos_pos_embed_from_grid(embed_dim, grid):
    # grid: (2, 1, H, W)
    assert embed_dim % 2 == 0

    # grid[0]: (1, H, W) 所有点的w坐标
    # grid[1]: (1, H, W) 所有点的h坐标

    # use half of dimensions to encode grid_h # 用一半维度编码h坐标
    emb_h = get_1d_sincos_pos_embed_from_grid(embed_dim // 2, grid[0])  # (H*W, embed_dim // 2)
    emb_w = get_1d_sincos_pos_embed_from_grid(embed_dim // 2, grid[1])  # (H*W, embed_dim // 2)

    emb = np.concatenate([emb_h, emb_w], axis=1)  # (H*W, embed_dim) 每个位置的编码前一半是 emb_h，后一半是 emb_w，使用 embed_dim/2 个频率
    return emb


def get_1d_sincos_pos_embed_from_grid(embed_dim, pos):
    """
    embed_dim: output dimension for each position
    pos: a list of positions to be encoded: size (1, H, W)
    out: (M, D)
    """
    assert embed_dim % 2 == 0
    # 频率生成
    omega = np.arange(embed_dim // 2, dtype=float)  # (D/2,)    # 通过 np.arange(embed_dim // 2)生成了一系列的索引 i，从而计算出了一组​​频率从高到低指数衰减​​的频率值
    omega /= embed_dim / 2.0
    omega = 1.0 / 10000**omega  # (D/2,)    生成一个长度为 D/2 的频率数组 omega，用于不同维度的编码。频率从高到低，指数变化

    pos = pos.reshape(-1)  # (M,)   # (M,)，M为所有位置点数
    out = np.einsum("m,d->md", pos, omega)  # (M, D/2), outer product 将每个位置与每个频率做乘法，得到一个 (M, D/2) 的矩阵

    emb_sin = np.sin(out)  # (M, D/2)
    emb_cos = np.cos(out)  # (M, D/2)

    emb = np.concatenate([emb_sin, emb_cos], axis=1)  # (M, D)  和原来的向量维度相同，每个位置的编码前一半是 sin，后一半是 cos，使用 D/2 个频率
    return emb


# --------------------------------------------------------
# Interpolate position embeddings for high-resolution
# References:
# DeiT: https://github.com/facebookresearch/deit
# --------------------------------------------------------
def interpolate_pos_embed(model, checkpoint_model):
    if "pos_embed" in checkpoint_model:
        pos_embed_checkpoint = checkpoint_model["pos_embed"]
        embedding_size = pos_embed_checkpoint.shape[-1]
        num_patches = model.patch_embed.num_patches
        num_extra_tokens = model.pos_embed.shape[-2] - num_patches
        # height (== width) for the checkpoint position embedding
        orig_size = int((pos_embed_checkpoint.shape[-2] - num_extra_tokens) ** 0.5)
        # height (== width) for the new position embedding
        new_size = int(num_patches**0.5)
        # class_token and dist_token are kept unchanged
        if orig_size != new_size:
            print("Position interpolate from %dx%d to %dx%d" % (orig_size, orig_size, new_size, new_size))
            extra_tokens = pos_embed_checkpoint[:, :num_extra_tokens]
            # only the position tokens are interpolated
            pos_tokens = pos_embed_checkpoint[:, num_extra_tokens:]
            pos_tokens = pos_tokens.reshape(-1, orig_size, orig_size, embedding_size).permute(0, 3, 1, 2)
            pos_tokens = torch.nn.functional.interpolate(pos_tokens, size=(new_size, new_size), mode="bicubic", align_corners=False)
            pos_tokens = pos_tokens.permute(0, 2, 3, 1).flatten(1, 2)
            new_pos_embed = torch.cat((extra_tokens, pos_tokens), dim=1)
            checkpoint_model["pos_embed"] = new_pos_embed
