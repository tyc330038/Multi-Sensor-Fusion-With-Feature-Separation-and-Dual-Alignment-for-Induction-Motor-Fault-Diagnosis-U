#!/usr/bin/python
# -*- coding:utf-8 -*-
from torch import nn
import torch
from torch_geometric.nn import GATConv, GATv2Conv, BatchNorm


class GraphAttentionNet(nn.Module):
    def __init__(self, in_channel= 128, out_channel=4, sensor_num=2):
        super(GraphAttentionNet, self).__init__()

        self.sensor_num =sensor_num
        self.gat1 = GATv2Conv(in_channel, in_channel//4, 8)
        self.bn1 = BatchNorm(in_channel*2)
        self.gat2 = GATv2Conv(in_channel*2, in_channel//4, 4)
        self.bn2 = BatchNorm(in_channel)



    def forward(self, x, edge_idx):
        B = x.shape[0] // self.sensor_num
        x, info = self.gat1(x, edge_idx, return_attention_weights=True)
        x = self.bn1(x)
        x, info  = self.gat2(x, edge_idx, return_attention_weights=True)
        x = self.bn2(x)

        edge_atrr = torch.mean(info[1], 1)
        cross_edge_index = B*self.sensor_num*(self.sensor_num-1)
        front_2edge = edge_atrr[:cross_edge_index].view(B, -1)  # 前128元素 → 64样本×2特征
        back_2edge = edge_atrr[cross_edge_index:].view(B, -1)  # 后128元素 → 64样本×2特征
        edge_atrr = torch.cat([front_2edge, back_2edge], dim=1)  # dim=1 表示拼接特征维度
        return x, edge_atrr