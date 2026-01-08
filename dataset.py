# --------------------------------------------------------
# Image as a Foreign Language: BEiT Pretraining for Vision and Vision-Language Tasks (https://arxiv.org/abs/2208.10442)
# Github source: https://github.com/microsoft/unilm/tree/master/beit3
# Copyright (c) 2023 Microsoft
# Licensed under The MIT License [see LICENSE for details]
# --------------------------------------------------------'

import os
import json
import random
import torch
import glob
from timm.data.constants import IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD, IMAGENET_INCEPTION_MEAN, IMAGENET_INCEPTION_STD

import utils
import pandas as pd
import numpy as np
import h5py

from torch.utils.data import DataLoader

class BaseDataset(torch.utils.data.Dataset):
    def __init__(
        self, data_path, split, task=None, k_fold=0, max_tiles=100000, shuffle_tiles=False
    ):
        index_files = self.get_index_files(split, k_fold=k_fold, task=task)
        self.data_path = data_path
        items = []
        self.index_files = index_files
        self.max_tiles = max_tiles
        self.shuffle_tiles = shuffle_tiles

        offset = 0
        for _index_file in index_files:
            index_file = os.path.join(data_path, task, _index_file)
            with open(index_file, mode="r", encoding="utf-8") as reader:
                for line in reader:
                    data = json.loads(line)
                    items.append(data)
                offset = len(items)
        self.items = items
        self.split = split

    @staticmethod
    def get_index_files(split):
        raise NotImplementedError()
    
    def __getitem__(self, index: int):
        raise NotImplementedError()

    def __len__(self) -> int:
        return len(self.items)

    def __repr__(self) -> str:
        head = "Dataset " + self.__class__.__name__
        body = '{' + "\n  Number of items: %s," % self.__len__()
        body += "\n  data root = %s," % self.data_path
        body += "\n  split = %s," % self.split
        body += "\n  dataset index files = %s" % str(self.index_files)
        body += "\n}"

        return head + body


def _write_data_into_jsonl(items, jsonl_file):
    os.makedirs(os.path.dirname(jsonl_file), exist_ok=True)
    with open(jsonl_file, mode="w", encoding="utf-8") as writer:
        for data in items:
            writer.write(json.dumps(data, indent=None))
            writer.write('\n')
    print("Write %s with %d items !" % (jsonl_file, len(items)))


def df_prep(data, label_dict, ignore, label_col):   # 对原始的 DataFrame 数据进行标签标准化和过滤
    if label_col != 'label':
        data['label'] = data[label_col].copy()  # 如果指定的标签列不是 'label'，则复制一份到 'label' 列

    mask = data['label'].isin(ignore)   # 找出需要忽略的标签（如某些类别不参与训练）
    data = data[~mask]  # 去除这些行
    data.reset_index(drop=True, inplace=True)   # 重置索引，避免索引不连续
    for i in data.index:
        key = data.loc[i, 'label']  # 取出当前样本的标签
        if isinstance(key, str):
            data.at[i, 'label'] = label_dict[key]   # 用 label_dict 映射成标准化后的标签（如数字编码）
        else:
            data.at[i, 'label'] = label_dict[str(int(key))]  # 处理非字符串标签，转换为字符串后映射
    
    data['label'] = data['label'].astype(int)

    return data


class SubtypingDataset(BaseDataset):
    def __init__(self, data_path, split, task, k_fold, image_dir, seq_parallel=False, max_tiles=100000, shuffle_tiles=False):
        super().__init__(
            data_path=data_path, split=split, task=task, k_fold=k_fold,  max_tiles=max_tiles, shuffle_tiles=shuffle_tiles
        )
        self.k_fold = k_fold
        self.image_dir = image_dir
        self.seq_parallel = seq_parallel
        pt_files = [f for f in os.listdir(image_dir) if f.lower().endswith('.pt')]
        h5_files = [f for f in os.listdir(image_dir) if f.lower().endswith('.h5')]
        if pt_files:
            self.file_format = 'pt'
        elif h5_files:
            self.file_format = 'h5'
        else:
            raise RuntimeError("No .pt or .h5 files found in image_dir")

    def shuffle_data(self, images: torch.Tensor, coords: torch.Tensor) -> tuple:
        '''Shuffle the serialized images and coordinates'''
        indices = torch.randperm(len(images))   # 生成长度为 N 的随机排列索引（0..N-1 的打乱顺序）
        images_ = images[indices]
        coords_ = coords[indices]
        return images_, coords_

    def read_assets_from_h5(self, h5_path: str) -> tuple:
        '''Read the assets from the h5 file'''
        assets = {}
        attrs = {}
        with h5py.File(h5_path, 'r') as f:
            for key in f.keys():
                assets[key] = f[key][:] # f[key][:] 表示对该数据集做完整切片，等价于“读出全部数据”为 ndarray
                if f[key].attrs is not None:    # f[key].attrs 是 h5py 的 AttributeManager，类似字典，存放该数据集/组的元数据（例如尺度、单位、版本、描述等）
                    attrs[key] = dict(f[key].attrs) # dict(f[key].attrs) 把这些属性转成普通 Python 字典
        return assets, attrs

    @staticmethod
    def get_index_files(split, k_fold=0, task=None):
        if split == "train":
            return ("{}.train.index.{}.jsonl".format(task, k_fold), )
        elif split == "val":
            return ("{}.val.index.{}.jsonl".format(task, k_fold), )
        elif split == "test":
            return ("{}.test.index.{}.jsonl".format(task, k_fold), )
        else:
            raise RuntimeError("split %s is not found!" % split)


    def __getitem__(self, index: int):
        item = self.items[index]
        if self.seq_parallel:
            img_path = item["slide_id"] + "_{}.{}".format(utils.get_rank(), self.file_format)
        else:
            img_path = item["slide_id"] + ".{}".format(self.file_format)
        data = self._get_image(os.path.join(self.image_dir, img_path))
        data["label"] = torch.from_numpy(np.array(item["label"]))
        data["slide_id"] = item["slide_id"] + "_{}".format(utils.get_rank()) if self.seq_parallel else item["slide_id"]
        return data


    def _get_image(self, img_path: str):
        if self.file_format == 'pt':
            image = torch.load(img_path)
            coord = 0
        else:
            asset, _ = self.read_assets_from_h5(img_path)  # 读取 WSI 的 tile embeddings 和 tile 的坐标
            image = torch.from_numpy(asset['features'])   # asset['features'] 是 ndarray，把它转成张量
            coord = torch.from_numpy(asset['coords'])  # asset['coords'] 是 ndarray，把它转成张量

            # if shuffle the data
            if self.shuffle_tiles:
                image, coord = self.shuffle_data(image, coord)  # 打乱 tile 的顺序

            if image.size(0) > self.max_tiles: # 如果当前 WSI 的 tile 数量（即 images 的第 0 维长度）大于最大允许的 tile 数（self.max_tiles），就只保留前 self.max_tiles 个 tile，截断多余的部分
                image = image[:self.max_tiles, :] # images 是一个二维张量（PyTorch Tensor），形状通常为 [N, D]
            if coord.size(0) > self.max_tiles:
                coord = coord[:self.max_tiles, :]
        
        # set the input dict
        data_dict = {'image': image,
                'img_len': image.size(0),
                'pad_mask': 0,
                'coord': coord}
        return data_dict

    @staticmethod
    def _make_index(task, data_path, csv_path, k_fold, index_path, ignore, label_dict, split):
        items = []  # 初始化一个空列表，用于存储后续处理生成的每条数据记录（包含图像路径和标签的字典）
        index_file = os.path.join(index_path, f"{task}.{split}.index.{k_fold}.jsonl")   # 根据函数参数（如任务名称task、数据分割类型split、折数k_fold等）构建最终的索引文件完整保存路径
        
        slide_data = pd.read_csv(csv_path)
        slide_data = df_prep(slide_data, label_dict, ignore, label_col="label") # 根据label_dict（标签映射字典）将原始数据中的标签（此处指定列名为"oncotree_code"）转换为模型训练所需的标准格式，并可能根据ignore参数过滤掉无效或不关注的类别

        # slide_data['slide_id'] = slide_data['slide_id'].apply(lambda x: x.replace(".svs", ""))    # 用于camelyon16数据集，去掉文件名中的 .svs 后缀
        slide_data['slide_id'] = slide_data['slide_id'] # 用于tcga_brca数据集，保持文件名不变

        slide_data_split = slide_data[['slide_id', 'label']][slide_data['split'] == split]
        is_pt = False
        for data in os.listdir(data_path):
            if data.endswith('.pt'):
                is_pt = True
                break
        for index, row in slide_data_split.iterrows():
            items.append({
                "slide_id": row["slide_id"],
                "label": row["label"],
            })
            if is_pt:
                file_path = os.path.join(data_path, f"{row['slide_id']}.pt")
            else:
                file_path = os.path.join(data_path, f"{row['slide_id']}.h5")
            if not os.path.exists(file_path):
                print("file {} do not exists, in {}".format(row["slide_id"], data_path))

        _write_data_into_jsonl(items, index_file)


    @classmethod
    def make_dataset_index(cls, task, csv_path, data_path, k_fold, index_path, ignore, label_dict):
        cls._make_index(
             task=task, csv_path=csv_path, data_path=data_path, k_fold=k_fold, index_path=index_path, 
             ignore=ignore, label_dict=label_dict, split="train",
        )
        cls._make_index(
             task=task, csv_path=csv_path, data_path=data_path, k_fold=k_fold, index_path=index_path, 
             ignore=ignore, label_dict=label_dict, split="val",
        )
        cls._make_index(
             task=task, csv_path=csv_path, data_path=data_path, k_fold=k_fold, index_path=index_path, 
             ignore=ignore, label_dict=label_dict, split="test",
        )

# Pretrain Dataset
class PretrainDataset(torch.utils.data.Dataset):
    def __init__(self, image_dir, seq_parallel=False, max_tiles=100000, shuffle_tiles=False):
        super().__init__()
        self.image_dir = image_dir
        self.seq_parallel = seq_parallel
        self.max_tiles = max_tiles
        self.shuffle_tiles = shuffle_tiles
        pt_files = [f for f in os.listdir(image_dir) if f.lower().endswith('.pt')]
        h5_files = [f for f in os.listdir(image_dir) if f.lower().endswith('.h5')]
        self.items = [os.path.splitext(f)[0] for f in os.listdir(image_dir) if f.lower().endswith('.pt') or f.lower().endswith('.h5')]
        if pt_files:
            self.file_format = 'pt'
        elif h5_files:
            self.file_format = 'h5'
        else:
            raise RuntimeError("No .pt or .h5 files found in image_dir")


    def shuffle_data(self, images: torch.Tensor, coords: torch.Tensor) -> tuple:
        '''Shuffle the serialized images and coordinates'''
        indices = torch.randperm(len(images))   # 生成长度为 N 的随机排列索引（0..N-1 的打乱顺序）
        images_ = images[indices]
        coords_ = coords[indices]
        return images_, coords_


    def read_assets_from_h5(self, h5_path: str) -> tuple:
        '''Read the assets from the h5 file'''
        assets = {}
        attrs = {}
        with h5py.File(h5_path, 'r') as f:
            for key in f.keys():
                assets[key] = f[key][:] # f[key][:] 表示对该数据集做完整切片，等价于“读出全部数据”为 ndarray
                if f[key].attrs is not None:    # f[key].attrs 是 h5py 的 AttributeManager，类似字典，存放该数据集/组的元数据（例如尺度、单位、版本、描述等）
                    attrs[key] = dict(f[key].attrs) # dict(f[key].attrs) 把这些属性转成普通 Python 字典
        return assets, attrs


    def __getitem__(self, index: int):
        item = self.items[index]
        if self.seq_parallel:
            img_path = item + "_{}.{}".format(utils.get_rank(), self.file_format)
        else:
            img_path = item + ".{}".format(self.file_format)
        data = self._get_image(os.path.join(self.image_dir, img_path))
        data["slide_id"] = item + "_{}".format(utils.get_rank()) if self.seq_parallel else item
        data["label"] = None
        return data


    def _get_image(self, img_path: str):
        if self.file_format == 'pt':
            image = torch.load(img_path)
            coord = 0
        else:
            asset, _ = self.read_assets_from_h5(img_path)  # 读取 WSI 的 tile embeddings 和 tile 的坐标
            image = torch.from_numpy(asset['features'])   # asset['features'] 是 ndarray，把它转成张量
            coord = torch.from_numpy(asset['coords'])  # asset['coords'] 是 ndarray，把它转成张量

            # if shuffle the data
            if self.shuffle_tiles:
                image, coord = self.shuffle_data(image, coord)  # 打乱 tile 的顺序

            if image.size(0) > self.max_tiles: # 如果当前 WSI 的 tile 数量（即 images 的第 0 维长度）大于最大允许的 tile 数（self.max_tiles），就只保留前 self.max_tiles 个 tile，截断多余的部分
                image = image[:self.max_tiles, :] # images 是一个二维张量（PyTorch Tensor），形状通常为 [N, D]
            if coord.size(0) > self.max_tiles:
                coord = coord[:self.max_tiles, :]
        
        # set the input dict
        data_dict = {'image': image,
                'img_len': image.size(0),
                'pad_mask': 0,
                'coord': coord}
        return data_dict


task2dataset = {
    "camelyon16_binary": SubtypingDataset,
    "tcga_brca_binary": SubtypingDataset,
    "tcga_nsclc_binary": SubtypingDataset,
}


def create_dataloader(dataset, is_train, batch_size, num_workers, pin_mem, seq_parallel=False, seed=None):
    if is_train:
        if seq_parallel:    # 序列并行
            generator = torch.Generator()  
            generator.manual_seed(seed) # 固定随机种子，保证多卡时每个进程采样一致
            sampler = torch.utils.data.RandomSampler(dataset, generator=generator)  # 随机采样数据，保证每个 epoch 数据顺序不同
        else:
            num_tasks = utils.get_world_size()
            global_rank = utils.get_rank()  # 获取分布式训练的总进程数（num_tasks）和当前进程的 rank（global_rank）

            sampler = torch.utils.data.DistributedSampler(
                dataset, num_replicas=num_tasks, rank=global_rank, shuffle=is_train
            )   # 自动将数据集分成多份，每个进程只采样自己负责的数据，保证多卡训练时数据不重复。
    else:   # 验证/测试模式
        sampler = torch.utils.data.SequentialSampler(dataset)   # 按顺序采样数据，保证评估时数据顺序一致。
    
    return torch.utils.data.DataLoader(
        dataset, sampler=sampler,
        batch_size=batch_size,
        num_workers=num_workers,
        pin_memory=pin_mem,
        drop_last=is_train,
        collate_fn=utils.slide_collate_fn,
    )



def create_dataset_by_split(args, split, is_train=True):
    dataset_class = task2dataset[args.task]
    dataset = dataset_class(
        data_path=args.data_path, split=split, task=args.task, k_fold=args.k_fold, 
        image_dir=args.image_dir, seq_parallel=args.seq_parallel 
    )
    if is_train:
        batch_size = args.batch_size
    elif hasattr(args, "eval_batch_size") and args.eval_batch_size is not None:
        batch_size = args.eval_batch_size
    else:
        batch_size = int(args.batch_size * 1.0)

    return create_dataloader(
        dataset, is_train=is_train, batch_size=batch_size, 
        num_workers=args.num_workers, pin_mem=args.pin_mem,
        seq_parallel=args.seq_parallel, seed=args.seed,
    )


def create_downstream_dataset(args, is_eval=False, is_pretrain=False):
    if is_pretrain:
        dataset = PretrainDataset(
            image_dir=args.image_dir,
            seq_parallel=args.seq_parallel,
            max_tiles=getattr(args, "max_tiles", 100000),
            shuffle_tiles=getattr(args, "shuffle_tiles", False),
        )
        return create_dataloader(
            dataset, is_train=True, batch_size=args.batch_size,
            num_workers=args.num_workers, pin_mem=args.pin_mem,
            seq_parallel=args.seq_parallel, seed=args.seed,
        )
    if is_eval:
        return create_dataset_by_split(args, split="test", is_train=False)
    else:
        return \
            create_dataset_by_split(args, split="train", is_train=True), \
            create_dataset_by_split(args, split="val", is_train=False),


if __name__ == "__main__":
    dataset = PretrainDataset(
        image_dir="/data/slide_files/nas/vol2/Public_Data/benchmark/TCGA-BRCA/preprocessed/conch_v1/",
    )
    for data in dataset:
        print(data['image'].shape, data['img_len'], data['slide_id'], data['label'])
