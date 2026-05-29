import torch
import torch.nn.functional as F


def fcgcl_intra_loss(
    cs_source: torch.Tensor,
    cs_target: torch.Tensor,
    label_source: torch.Tensor,
    label_target: torch.Tensor,
    tau: float = 0.1,
    eps: float = 1e-8
) -> torch.Tensor:
    """
    正样本：同标签 + 同传感器
    负样本：不同标签 + 同传感器
    """

    def compute_single_modal_loss(feat, labels):
        B, N, D = feat.shape
        normalized_feat = F.softmax(feat + eps, dim=-1)  # [B, N, D]

        # 标签匹配：同标签=1
        label_match = (labels.unsqueeze(0) == labels.unsqueeze(1)).float()  # [B,B]
        label_match.fill_diagonal_(0)

        # 模态匹配：同位置模态=1
        modal_idx = torch.arange(N, device=feat.device)
        modal_match = (modal_idx.unsqueeze(0) == modal_idx.unsqueeze(1)).float()
        modal_match = modal_match.unsqueeze(0).unsqueeze(0)  # [1,1,N,N]

        # 相似度矩阵
        feat_t = normalized_feat.transpose(1, 2)  # [B, D, N]
        sim = torch.einsum("b d m, k m d -> b k", feat_t, normalized_feat) / tau
        sim = sim.unsqueeze(2).unsqueeze(3).expand(-1, -1, N, N)  # [B,B,N,N]

        # 正负掩码
        pos_mask = label_match.unsqueeze(2).unsqueeze(3) * modal_match
        neg_mask = (1 - label_match.unsqueeze(2).unsqueeze(3)) * modal_match

        # 求和
        pos_sum = (sim * pos_mask).sum(dim=[2, 3])
        neg_sum = (sim * neg_mask).sum(dim=[2, 3])

        pos_sum_vec = pos_sum.sum(dim=1)
        neg_sum_vec = neg_sum.sum(dim=1)
        total_sum = pos_sum_vec + neg_sum_vec + eps

        loss_vec = -torch.log(pos_sum_vec / total_sum + eps)
        return loss_vec.mean()

    # ==================== 分别计算，再平均 ====================
    loss_source = compute_single_modal_loss(cs_source, label_source)
    loss_target = compute_single_modal_loss(cs_target, label_target)

    loss = (loss_source + loss_target) / 2.0
    return torch.clamp(loss, min=-1e5, max=1e5)



def fcgcl_inter_loss(
    cs_source: torch.Tensor,
    cs_target: torch.Tensor,
    label_source: torch.Tensor,
    label_target: torch.Tensor,
    tau: float = 0.1,
    eps: float = 1e-8
) -> torch.Tensor:
    """
    正样本 = 同标签 + 不同传感器
    负样本 = 不同标签 + 不同传感器
    """
    # ==================== 工具函数：单域内部跨传感器损失 ====================
    def compute_single_inter_loss(feat, labels):
        B, N, D = feat.shape
        normalized_feat = F.softmax(feat + eps, dim=-1)  # [B, N, D]

        # 1. 标签匹配：同标签=1
        label_match = (labels.unsqueeze(0) == labels.unsqueeze(1)).float()  # [B, B]

        # 2. 传感器匹配：不同传感器=1
        sensor_idx = torch.arange(N, device=feat.device)
        sensor_match = (sensor_idx.unsqueeze(0) != sensor_idx.unsqueeze(1)).float()  # [N, N]

        # 3. 相似度矩阵 [B, B]
        feat_t = normalized_feat.transpose(1, 2)  # [B, D, N]
        sim = torch.einsum('b d m, k m d -> b k', feat_t, normalized_feat) / tau
        sim = sim.unsqueeze(2).unsqueeze(3).expand(B, B, N, N)  # [B,B,N,N]

        # 4. 正负样本掩码
        pos_mask = label_match.unsqueeze(2).unsqueeze(3) * sensor_match.unsqueeze(0).unsqueeze(0)
        neg_mask = (1 - label_match).unsqueeze(2).unsqueeze(3) * sensor_match.unsqueeze(0).unsqueeze(0)

        # 5. 求和
        pos_sum = (sim * pos_mask).sum(dim=(2, 3))
        neg_sum = (sim * neg_mask).sum(dim=(2, 3))

        pos_total = pos_sum.sum(dim=1)
        neg_total = neg_sum.sum(dim=1)
        total = pos_total + neg_total + eps

        # 损失
        loss_vec = -torch.log(pos_total / total + eps)
        return loss_vec.mean()

    # ==================== 分别计算，再平均 ====================
    loss_source = compute_single_inter_loss(cs_source, label_source)
    loss_target = compute_single_inter_loss(cs_target, label_target)

    # 总损失 = 平均
    loss = (loss_source + loss_target) / 2.0
    return torch.clamp(loss, min=-1e5, max=1e5)