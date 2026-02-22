# This implementation is adapted from:
# Xu Yan, "Pointnet/Pointnet++ Pytorch", 2019.
# https://github.com/yanx27/Pointnet_Pointnet2_pytorch
# Modifications were made to integrate the code into the master thesis framework.


import torch.nn as nn
import torch.nn.functional as F

from .utils import (
    PointNetSetAbstraction,
    PointNetSetAbstractionMsg,
)


class PointNet(nn.Module):
    def __init__(self, num_classes, normal_channel=False):
        super(PointNet, self).__init__()
        in_channel = 6 if normal_channel else 0
        self.normal_channel = normal_channel
        self.sa1 = PointNetSetAbstractionMsg(
            # npoint=64,
            npoint=128,
            # radius_list=[0.05, 0.1, 0.2],
            radius_list=[0.1, 0.2, 0.4],
            # nsample_list=[16, 32, 64],
            nsample_list=[16, 32, 128],
            in_channel=in_channel,
            # mlp_list=[[16, 16, 32], [32, 32, 64], [32, 48, 64]],
            mlp_list=[[32, 32, 64], [64, 64, 128], [64, 96, 128]],
        )
        self.sa2 = PointNetSetAbstractionMsg(
            npoint=32,
            # radius_list=[0.1, 0.2, 0.4],
            radius_list=[0.2, 0.4, 0.8],
            # nsample_list=[16, 32, 64],
            nsample_list=[32, 64, 128],
            # in_channel=160, # 320
            in_channel=320,
            # mlp_list=[[32, 32, 64], [64, 64, 128], [64, 64, 128]], #[[64, 64, 128], [128, 128, 256], [128, 128, 256]]
            mlp_list=[[64, 64, 128], [128, 128, 256], [128, 128, 256]],
        )
        self.sa3 = PointNetSetAbstraction(
            # None, None, None, 320 + 3, [128, 256, 512], True #[256, 512, 1024]
            None,
            None,
            None,
            640 + 3,
            [256, 512, 1024],
            True,
        )
        # self.fc1 = nn.Linear(512, 256)
        self.fc1 = nn.Linear(1024, 512)
        # self.bn1 = nn.BatchNorm1d(256)
        self.bn1 = nn.BatchNorm1d(512)
        self.drop1 = nn.Dropout(0.4)
        # self.fc2 = nn.Linear(256, 128)
        self.fc2 = nn.Linear(512, 256)
        # self.bn2 = nn.BatchNorm1d(128)
        self.bn2 = nn.BatchNorm1d(256)
        self.drop2 = nn.Dropout(0.5)
        # self.fc3 = nn.Linear(128, num_classes)
        self.fc3 = nn.Linear(256, num_classes)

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
        # x = l3_points.view(B, 512)  #1024
        x = l3_points.view(B, 1024)
        x = self.drop1(F.relu(self.bn1(self.fc1(x))))
        x = self.drop2(F.relu(self.bn2(self.fc2(x))))
        x = self.fc3(x)
        x = F.log_softmax(x, -1)

        return x, l3_points
