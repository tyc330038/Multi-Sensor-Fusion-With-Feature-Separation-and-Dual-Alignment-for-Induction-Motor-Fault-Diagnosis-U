import torch
import torch.nn as nn


class backboneNet1D(nn.Module):
    def __init__(self, dim, in_channels=1):
        super(backboneNet1D, self).__init__()
        self.feature_extractor = nn.Sequential(
            nn.Conv1d(in_channels=in_channels, out_channels=16, kernel_size=15),
            nn.BatchNorm1d(16),
            nn.ReLU(inplace=True),
            nn.Conv1d(16, 32, kernel_size=3),
            nn.BatchNorm1d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(kernel_size=2, stride=2),
            nn.Conv1d(32, 64, kernel_size=3),
            nn.BatchNorm1d(64),
            nn.ReLU(inplace=True),
            nn.Conv1d(64, 128, kernel_size=3),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.AdaptiveMaxPool1d(4),
            nn.Flatten()
        )
    def forward(self, x):
        x = self.feature_extractor(x)
        return x

class backboneNet2D(nn.Module):
    def __init__(self, dim, in_channels):
        super(backboneNet2D, self).__init__()
        self.feature_extractor = nn.Sequential(
            # 第一层2D卷积
            nn.Conv2d(in_channels=in_channels, out_channels=16, kernel_size=(3, 3), padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),

            # 第二层2D卷积
            nn.Conv2d(16, 32, kernel_size=(3, 3), padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=(2, 2), stride=2),  # 池化后尺寸变为 (16, 8)

            # 第三层2D卷积
            nn.Conv2d(32, 64, kernel_size=(3, 3), padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),

            # 第四层2D卷积
            nn.Conv2d(64, 128, kernel_size=(3, 3), padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),

            # 自适应池化到固定大小 (2, 2)
            nn.AdaptiveMaxPool2d((2, 2)),

            # 展平特征图
            nn.Flatten()
        )

    def forward(self, x):
        x = self.feature_extractor(x)

        return x