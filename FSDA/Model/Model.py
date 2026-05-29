import torch
import torch.nn as nn
from collections import OrderedDict
from Model.Backbone import backboneNet1D
from Model.GAT_Pytorch import GraphAttentionNet

def create_batch_graph_edges(B, N, device=None):
    row = torch.arange(N, device=device).repeat_interleave(N)
    col = torch.arange(N, device=device).repeat(N)

    offsets = torch.arange(B, device=device) * N

    edge_index = torch.stack([
        row.repeat(B) + offsets.repeat_interleave(N * N),
        col.repeat(B) + offsets.repeat_interleave(N * N)
    ])

    return edge_index

class FusionNetwork(nn.Module):
    def __init__(self, n_class, dim, sensor_num):
        super(FusionNetwork, self).__init__()

        self.dim = dim
        self.sensor_num = sensor_num


        self.feature_extractors = nn.ModuleList([
            backboneNet1D(self.dim * 2) for _ in range(sensor_num)
        ])


        self.classifiers = nn.ModuleList([
            nn.Sequential(OrderedDict([
                ('fc', nn.Linear(dim, n_class))
            ])) for _ in range(sensor_num)
        ])


        self.classifier_fusion = nn.Sequential(OrderedDict([
            ('fc1', nn.Linear(self.dim, n_class)),
        ]))

        self.Proj = nn.Sequential(nn.Linear(self.dim, 128),
                                   nn.ReLU(inplace=True),
                                   nn.Linear(128, 64))


        self.GAT = GraphAttentionNet(in_channel=self.dim, sensor_num=sensor_num)

        self.Linear_fusion = nn.Linear(in_features=dim*sensor_num,out_features=128)

        self.w = torch.ones(self.sensor_num+1, requires_grad=False, device='cuda')/(self.sensor_num+1)

        self.linear_shared = nn.Sequential(nn.Linear(128 * 4, dim),
            nn.ReLU(inplace=True),
            nn.Dropout())
        self.linear_private = nn.ModuleList([
            nn.Sequential(nn.Linear(128 * 4, dim),
                          nn.ReLU(inplace=True),
                          nn.Dropout()) for _ in range(sensor_num)
        ])



    def forward(self, data_source, data_target=None, Source_only=False):
        B = data_source.shape[0]
        feature_source = [self.feature_extractors[i](data_source[:, i]) for i in range(self.sensor_num)]
        feature_source = torch.stack(feature_source, dim=1)

        feature_source_shared = [self.linear_shared(feature_source[:, i]) for i in range(self.sensor_num)]
        feature_source_shared = torch.stack(feature_source_shared, dim=1)
        feature_source_private = [self.linear_private[i](feature_source[:, i]) for i in range(self.sensor_num)]
        feature_source_private = torch.stack(feature_source_private, dim=1)


        graph_source = feature_source_shared.view(-1, self.dim)
        edge_idx1 = create_batch_graph_edges(B, self.sensor_num, device=graph_source.device)
        graph_output = self.GAT(graph_source, edge_idx1)
        feature_source_shared_gat = graph_output[0].reshape(B, self.sensor_num, -1)
        edge_source = graph_output[1]
        edge_source_head = graph_output[1]

        feature_source_shared_fusion = feature_source_shared_gat.reshape(B, -1)
        feature_source_shared_fusion = self.Linear_fusion(feature_source_shared_fusion)



        logit_source_private = [self.classifiers[i](feature_source_private[:, i]) for i in range(self.sensor_num)]
        logit_source_private = torch.stack(logit_source_private, dim=1)
        logit_source_shared = self.classifier_fusion(feature_source_shared_fusion)


        if Source_only:


            logits_results_final = (self.w[:self.sensor_num].view(1, self.sensor_num, 1) * torch.softmax(logit_source_private, -1)).sum(
                dim=1) + \
                                   self.w[-1] * torch.softmax(logit_source_shared, -1)

            logits_results = {}
            logits_results['private'] = logit_source_private
            logits_results['shared'] = logit_source_shared
            logits_results['final'] = logits_results_final

            feature_results = {}
            feature_results['private'] = feature_source_private
            feature_results['shared'] = feature_source_shared
            feature_results['fusion'] = feature_source_shared_fusion

            to_select = {}
            to_select['feat'] = feature_results
            to_select['logit'] = logits_results

            to_select['edge_matrix_source'] = edge_source_head

            return to_select

        feature_target = [self.feature_extractors[i](data_target[:, i]) for i in range(self.sensor_num)]
        feature_target = torch.stack(feature_target, dim=1)

        feature_target_shared = [self.linear_shared(feature_target[:, i]) for i in range(self.sensor_num)]
        feature_target_shared = torch.stack(feature_target_shared, dim=1)
        feature_target_private = [self.linear_private[i](feature_target[:, i]) for i in range(self.sensor_num)]
        feature_target_private = torch.stack(feature_target_private, dim=1)


        graph_target = feature_target_shared.view(-1, self.dim)
        edge_idx2 = create_batch_graph_edges(B, self.sensor_num, device=graph_target.device)
        graph_output = self.GAT(graph_target, edge_idx2)
        feature_target_shared_gat = graph_output[0].reshape(B, self.sensor_num, -1)
        edge_target = graph_output[1]
        edge_target_head = graph_output[1]

        feature_target_shared_fusion = feature_target_shared_gat.reshape(B, -1)
        feature_target_shared_fusion = self.Linear_fusion(feature_target_shared_fusion)

        logit_target_private = [self.classifiers[i](feature_target_private[:, i]) for i in range(self.sensor_num)]
        logit_target_private = torch.stack(logit_target_private, dim=1)
        logit_target_shared = self.classifier_fusion(feature_target_shared_fusion)

        cs_source = [self.Proj(feature_source_shared[:, i]) for i in range(self.sensor_num)]
        cs_target = [self.Proj(feature_target_shared[:, i]) for i in range(self.sensor_num)]


        cs_source = torch.stack(cs_source, dim=1)
        cs_target = torch.stack(cs_target, dim=1)


        feature_results = {}
        feature_results['source'] = {}
        feature_results['target'] = {}
        feature_results['source']['private'] = feature_source_private
        feature_results['source']['shared'] = feature_source_shared
        feature_results['source']['fusion'] = feature_source_shared_fusion
        feature_results['source']['local'] = graph_source.reshape(B, self.sensor_num, -1)
        feature_results['target']['private'] = feature_target_private
        feature_results['target']['shared'] = feature_target_shared
        feature_results['target']['fusion'] = feature_target_shared_fusion
        feature_results['target']['local'] = graph_target.reshape(B, self.sensor_num, -1)

        cs_results = {}
        cs_results['source'] = cs_source
        cs_results['target'] = cs_target
        logits_results = {}
        logits_results['source'] = logit_source_private
        logits_results['target'] = logit_target_private
        logits_results['commom'] = torch.stack([logit_source_shared, logit_target_shared], dim=1)

        to_select = {}
        to_select['feat'] = feature_results
        to_select['logit'] = logits_results
        to_select['cs'] = cs_results


        return to_select


