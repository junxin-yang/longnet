import torch
import torch.nn as nn
from torch import Tensor
from slide_encoder import slide_encoder
import timm
from timm.models.registry import register_model
import huggingface_hub
import os
from collections import OrderedDict
from functools import partial
from torch.utils.checkpoint import checkpoint


class SlideEncoderForClassification(nn.Module):
    def __init__(self, in_chans, num_classes, embed_dim, depth, drop_rate, num_heads, mlp_ratio, flash_attention, use_head_offsets,
                 dilated_ratio, segment_length, global_pooling=True, norm_layer=partial(nn.LayerNorm, eps=1e-6), use_checkpoint=True, **kwargs):
        super(SlideEncoderForClassification, self).__init__()
        self.global_pooling = global_pooling
        self.depth = depth
        self.use_checkpoint = use_checkpoint
        self.model = slide_encoder(
            in_chans=in_chans, embed_dim=embed_dim, depth=depth, drop_rate=drop_rate, num_heads=num_heads, mlp_ratio=mlp_ratio, use_head_offsets=use_head_offsets,
            norm_layer=nn.LayerNorm, flash_attention=flash_attention, dilated_ratio=dilated_ratio, segment_length=segment_length, **kwargs
        )
        self.fc = nn.Linear(embed_dim, num_classes)
        self.fc_norm = norm_layer(embed_dim)
        self.fc.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            torch.nn.init.xavier_uniform_(m.weight)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    def get_num_layers(self):
        return self.depth
    

    @torch.jit.ignore
    def no_weight_decay(self):
        return {'model.pos_embed'}

    def forward(self, x: Tensor):

        def run_model(x):
            out = self.model(x)
            return out["image_latents"] if self.global_pooling else out["image_embedding"]
        if self.use_checkpoint:
            x_ = checkpoint(run_model, x)   # {'image_embedding': cls_emb, 'image_latents': img_emb}
        else:
            output = self.model(x)
            x_ = output["image_latents"] if self.global_pooling else output["image_embedding"]
        if self.global_pooling:
            x_ = x_.mean(dim=1)  # Global average pooling
            x_ = x_.squeeze(1)
        else:
            x_ = x_.squeeze(1)  # Use the class token embedding

        logits = self.fc(x_)
        return logits
    

def filter_state_dict(model, state_dict):
    model_dict = model.state_dict()
    filtered_dict = OrderedDict()
    for k, v in state_dict.items():
        if k in model_dict and model_dict[k].shape == v.shape:
            filtered_dict[k] = v
        else:
            print(f"Skip loading: {k}, expected shape {model_dict.get(k)}, got {v.shape}")
    return filtered_dict


def create_model(pretrained: str, model_arch: str, local_dir: str = os.path.join(os.path.expanduser("~"), ".cache/"), **kwargs):
    model = timm.create_model(model_arch, pretrained=False, **kwargs)    # 用 timm 库根据 model_arch 创建模型结构（timm 内部有很多模型的注册表），不加载预训练权重，in_chans 指定输入通道数，**kwargs 传递其他参数
    if pretrained is None:
        print("[93m Pretrained weights not found. Randomly initialized the model!")
        return model
    if pretrained.startswith("hf_hub:"):    # 如果 pretrained 以 "hf_hub:" 开头，说明要从 Hugging Face Hub 下载权重
        hub_name = pretrained.split(":")[1] # 提取仓库名称
        # huggingface_hub.hf_hub_download(hub_name, filename="slide_encoder.pth", force_download=False)
        huggingface_hub.hf_hub_download(hub_name, filename="slide_encoder.pth", cache_dir=local_dir, force_download=False)   # 解析仓库名 hub_name，下载 slide_encoder.pth 到本地 local_dir
        local_path = os.path.join(local_dir, "slide_encoder.pth")   # 设置 local_path 为下载后的文件路径
    else:
        local_path = pretrained # 否则，直接用本地路径 pretrained 作为权重文件路径

    if os.path.exists(local_path):  # 如果权重文件存在，加载权重字典 state_dict，并用 model.load_state_dict 加载到模型中（strict=False，允许部分参数不匹配）
        state_dict = torch.load(local_path, map_location="cpu")["model"]
        new_state_dict = OrderedDict()
        for k, v in state_dict.items():
            new_key = "model." + k  # 为每个键添加前缀
            new_state_dict[new_key] = v
        new_state_dict = filter_state_dict(model, new_state_dict)
        missing_keys, unexpected_keys = model.load_state_dict(new_state_dict, strict=False) # 加载预训练权重到模型中，strict=False 允许部分参数不匹配
        if len(missing_keys) > 0:
            for k in missing_keys:
                print("Missing ", k)

        if len(unexpected_keys) > 0:
            for k in unexpected_keys:
                print("Unexpected ", k)

        print("\033[92m Successfully Loaded Pretrained GigaPath model from {} \033[00m".format(pretrained)) # 打印加载成功提示
    else:
        print("\033[93m Pretrained weights not found at {}. Randomly initialized the model! \033[00m".format(local_path))   # 如果找不到权重文件，打印警告，模型将随机初始化

    return model


@register_model
def slide_encoder_subtyping(**kwargs):
    model = SlideEncoderForClassification(**kwargs)
    return model
