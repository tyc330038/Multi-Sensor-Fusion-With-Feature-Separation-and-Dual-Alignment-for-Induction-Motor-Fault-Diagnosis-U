import torch
from torch.utils.data import Dataset
from torchvision.transforms import Compose, Lambda  # 假设你用的是这类变换
from Datasets.sequence_aug import *


class dataset(Dataset):
    def __init__(self, data_tensor, label_tensor=None, test=False, transform=None):
        """
        初始化数据集（处理张量格式的数据和标签）

        参数:
            data_tensor: 形状为 [N, 3, 128] 的张量（所有样本的特征）
            label_tensor: 形状为 [N,] 的张量（所有样本的标签，test=True 时为 None）
            test: 是否为测试集（测试集可能无标签）
            transform: 数据增强变换（需兼容张量操作）
        """
        self.test = test
        self.seq_data = data_tensor  # 直接存储张量，不再转列表
        self.labels = label_tensor  # 标签张量（训练/验证集）

        # 定义默认变换（若未指定）
        self.transforms = Compose([
            # 1. 先将 PyTorch 张量转为 NumPy 数组（原变换基于 NumPy）
            Lambda(lambda x: x.cpu().numpy()),  # 若在GPU上，先转CPU再转NumPy

            # 2. 原 Reshape：transpose 转置（假设原 seq 是 (128, 3)，转置为 (3, 128)，需根据实际确认）
            Reshape(),  # 复用你的 Reshape 类

            # 3. 原 Normalize：按指定方式归一化（基于 NumPy 数组）
            Normalize(type='mean-std'),  # 复用你的 Normalize 类，需传入 normlizetype

            # 4. 原 Retype：转为 float32（NumPy 数组）
            Retype(),  # 复用你的 Retype 类

            # 5. 将处理后的 NumPy 数组转回 PyTorch 张量
            Lambda(lambda x: torch.from_numpy(x))
        ])

    def __len__(self):
        return self.seq_data.size(0)  # 用张量的 size(0) 获取样本数（替代 len(list)）

    def __getitem__(self, item):
        # 提取单个样本的特征（形状 [3, 128]
        seq = self.seq_data[item]
        eps = 1e-8
        seq = (seq - seq.mean(dim=2, keepdim=True)) / (seq.std(dim=2, keepdim=True) + eps)

        # # 应用变换（对整个样本的3个通道进行处理）
        # seq = self.transforms(seq)  # 变换需支持 [3, 128] 形状的张量

        if self.test:
            # 测试集返回特征和索引（item）
            return seq, item
        else:
            # 训练/验证集返回特征和对应的标签（标量）
            label = self.labels[item]  # 标签是标量张量
            return seq, label