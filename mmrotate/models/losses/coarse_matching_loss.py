import torch
import torch.nn as nn
from mmrotate.registry import MODELS


@MODELS.register_module()
class CoarseMatchingLoss(nn.Module):
    def __init__(self, focal_alpha=0.25, focal_gamma=2.0, pos_w=1.0, loss_weight=1.0):
        super().__init__()
        self.focal_alpha = focal_alpha
        self.focal_gamma = focal_gamma
        self.pos_w = pos_w
        self.loss_weight = loss_weight

    def forward(self, conf_matrix_0_to_1, conf_matrix_1_to_0, conf_matrix_gt, weight=None):

        pos_mask = conf_matrix_gt == 1
        c_pos_w = self.pos_w

        if not pos_mask.any():
            pos_mask[0, 0, 0] = True
            if weight is not None:
                weight[0, 0, 0] = 0.
            c_pos_w = 0.

        conf_matrix_0_to_1 = torch.clamp(conf_matrix_0_to_1, 1e-6, 1 - 1e-6)
        conf_matrix_1_to_0 = torch.clamp(conf_matrix_1_to_0, 1e-6, 1 - 1e-6)

        loss_pos = - self.focal_alpha * torch.pow(1 - conf_matrix_0_to_1[pos_mask], self.focal_gamma) * (
        conf_matrix_0_to_1[pos_mask]).log()
        loss_pos += - self.focal_alpha * torch.pow(1 - conf_matrix_1_to_0[pos_mask], self.focal_gamma) * (
        conf_matrix_1_to_0[pos_mask]).log()

        if weight is not None:
            loss_pos = loss_pos * weight[pos_mask]

        loss_c = (c_pos_w * loss_pos.mean())

        return loss_c * self.loss_weight