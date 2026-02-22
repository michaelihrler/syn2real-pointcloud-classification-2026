# This implementation is adapted from:
# Xu Yan, "Pointnet/Pointnet++ Pytorch", 2019.
# https://github.com/yanx27/Pointnet_Pointnet2_pytorch
# Modifications were made to integrate the code into the master thesis framework.


import torch.nn as nn
import torch.nn.functional as F

from .utils import PointNetSetAbstraction


class PointNet(nn.Module):
    def __init__(self, num_classes, normal_channel=False):
        super(PointNet, self).__init__()
        in_channel = 6 if normal_channel else 3
        self.normal_channel = normal_channel
        self.sa1 = PointNetSetAbstraction(
            npoint=64,
            radius=0.1,
            nsample=16,
            in_channel=in_channel,
            mlp=[32, 32, 64],
            group_all=False,
        )
        self.sa2 = PointNetSetAbstraction(
            npoint=16,
            radius=0.2,
            nsample=32,
            in_channel=64 + 3,
            mlp=[64, 64, 128],
            group_all=False,
        )
        self.sa3 = PointNetSetAbstraction(
            npoint=None,
            radius=None,
            nsample=None,
            in_channel=128 + 3,
            mlp=[128, 256, 512],
            group_all=True,
        )

        self.fc1 = nn.Linear(512, 256)
        self.bn1 = nn.BatchNorm1d(256)
        self.drop1 = nn.Dropout(0.4)
        self.fc2 = nn.Linear(256, 128)
        self.bn2 = nn.BatchNorm1d(128)
        self.drop2 = nn.Dropout(0.5)
        self.fc3 = nn.Linear(128, num_classes)

    def forward(self, xyz):
        B, _, _ = xyz.shape
        if self.normal_channel:
            if xyz.shape[1] < 6:
                raise ValueError(
                    "Input points do not have normal channels (expected 6, got {})".format(
                        xyz.shape[1]
                    )
                )
            norm = xyz[:, 3:, :]
            xyz = xyz[:, :3, :]
        else:
            norm = None
            if xyz.shape[1] != 3:
                raise ValueError(
                    "Input points should be 3-dimensional (x,y,z) when normal_channel is False, got {} dimensions.".format(
                        xyz.shape[1]
                    )
                )

        l1_xyz, l1_points = self.sa1(xyz, norm)
        l2_xyz, l2_points = self.sa2(l1_xyz, l1_points)
        l3_xyz, l3_points = self.sa3(l2_xyz, l2_points)
        x = l3_points.view(B, 512)  # 1024
        x = self.drop1(F.relu(self.bn1(self.fc1(x))))
        x = self.drop2(F.relu(self.bn2(self.fc2(x))))
        x = self.fc3(x)
        x = F.log_softmax(x, -1)

        return x, l3_points
