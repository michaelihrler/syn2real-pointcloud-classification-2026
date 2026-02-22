# This implementation is adapted from:
# Xu Yan, "Pointnet/Pointnet++ Pytorch", 2019.
# https://github.com/yanx27/Pointnet_Pointnet2_pytorch
# Modifications were made to integrate the code into the master thesis framework.


import torch.nn as nn
import torch.nn.functional as F


class NLL_Loss(nn.Module):
    def __init__(self):
        super(NLL_Loss, self).__init__()

    def forward(self, pred, target, trans_feat):
        total_loss = F.nll_loss(pred, target)

        return total_loss
