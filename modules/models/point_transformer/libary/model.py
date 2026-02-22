import torch
import torch.nn as nn
import torch.nn.functional as F

# ==========================================================
# Utilities
# ==========================================================

def square_distance(src, dst):
    # src: (B, N, 3), dst: (B, M, 3)
    return torch.sum((src.unsqueeze(2) - dst.unsqueeze(1)) ** 2, dim=-1)


def knn_point(k, xyz, new_xyz):
    # xyz: (B, N, 3), new_xyz: (B, M, 3)
    dist = square_distance(new_xyz, xyz)  # (B, M, N)
    _, idx = dist.topk(k, dim=-1, largest=False, sorted=False)
    return idx


def index_points(points, idx):
    # points: (B, N, C), idx: (B, M, k)
    B = points.shape[0]
    view_shape = list(idx.shape)
    view_shape[1:] = [1] * (len(view_shape) - 1)
    repeat_shape = list(idx.shape)
    repeat_shape[0] = 1
    batch_indices = torch.arange(B, device=points.device).view(view_shape).repeat(repeat_shape)
    return points[batch_indices, idx]


# ==========================================================
# Point Transformer Core (Zhao et al. 2021)
# ==========================================================

class PointTransformerLayer(nn.Module):
    def __init__(self, in_channels, out_channels, k=16):
        super().__init__()
        self.k = k

        self.fc_q = nn.Linear(in_channels, out_channels)
        self.fc_k = nn.Linear(in_channels, out_channels)
        self.fc_v = nn.Linear(in_channels, out_channels)

        self.fc_delta = nn.Sequential(
            nn.Linear(3, out_channels),
            nn.ReLU(),
            nn.Linear(out_channels, out_channels)
        )

        self.fc_gamma = nn.Sequential(
            nn.Linear(out_channels, out_channels),
            nn.ReLU(),
            nn.Linear(out_channels, out_channels)
        )

    def forward(self, x, pos):
        # x: (B, N, C), pos: (B, N, 3)
        idx = knn_point(self.k, pos, pos)        # (B, N, k)
        pos_j = index_points(pos, idx)           # (B, N, k, 3)
        x_j = index_points(x, idx)               # (B, N, k, C)

        q = self.fc_q(x).unsqueeze(2)             # (B, N, 1, C)
        k = self.fc_k(x_j)                        # (B, N, k, C)
        v = self.fc_v(x_j)                        # (B, N, k, C)

        delta = self.fc_delta(pos.unsqueeze(2) - pos_j)
        attn = self.fc_gamma(q - k + delta)
        attn = F.softmax(attn, dim=2)

        out = torch.sum(attn * (v + delta), dim=2)
        return out


class PointTransformerBlock(nn.Module):
    def __init__(self, channels, k=16):
        super().__init__()
        self.pt = PointTransformerLayer(channels, channels, k)
        self.norm = nn.LayerNorm(channels)

    def forward(self, x, pos):
        return self.norm(x + self.pt(x, pos))


class Stage(nn.Module):
    """Multiple PointTransformerBlocks at same resolution"""
    def __init__(self, channels, num_blocks, k=16):
        super().__init__()
        self.blocks = nn.ModuleList([
            PointTransformerBlock(channels, k) for _ in range(num_blocks)
        ])

    def forward(self, x, pos):
        for blk in self.blocks:
            x = blk(x, pos)
        return x


# ==========================================================
# Transition Down
# ==========================================================

class TransitionDown(nn.Module):
    def __init__(self, in_channels, out_channels, k=16, stride=4):
        super().__init__()
        self.k = k
        self.stride = stride

        self.mlp = nn.Sequential(
            nn.Linear(in_channels, out_channels),
            nn.ReLU(),
            nn.Linear(out_channels, out_channels)
        )

    def forward(self, x, pos):
        # Simple strided sampling (FPS replacement)
        pos_new = pos[:, ::self.stride, :]
        x_new = x[:, ::self.stride, :]

        idx = knn_point(self.k, pos, pos_new)
        x_grouped = index_points(x, idx)          # (B, N', k, C)
        x_grouped = self.mlp(x_grouped)
        x_new = torch.max(x_grouped, dim=2)[0]

        return x_new, pos_new


# ==========================================================
# Point Transformer Classifier (Zhao et al. 2021 style)
# ==========================================================

class PointTransformerClassifier(nn.Module):
    def __init__(self, num_classes, k=16):
        super().__init__()

        # (N, 3) -> (N, 32)
        self.embedding = nn.Linear(3, 32)

        # Encoder hierarchy
        self.stage1 = Stage(32, num_blocks=2, k=k)
        self.down1 = TransitionDown(32, 64, k)

        self.stage2 = Stage(64, num_blocks=2, k=k)
        self.down2 = TransitionDown(64, 128, k)

        self.stage3 = Stage(128, num_blocks=2, k=k)
        self.down3 = TransitionDown(128, 256, k)

        self.stage4 = Stage(256, num_blocks=2, k=k)

        # Classifier head
        self.classifier = nn.Sequential(
            nn.Linear(256, 256),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(256, num_classes)
        )

    def forward(self, x):
        # x: (B, N, 3)
        pos = x
        x = self.embedding(x)

        x = self.stage1(x, pos)
        x, pos = self.down1(x, pos)

        x = self.stage2(x, pos)
        x, pos = self.down2(x, pos)

        x = self.stage3(x, pos)
        x, pos = self.down3(x, pos)

        x = self.stage4(x, pos)

        # Global Average Pooling
        x = x.mean(dim=1)
        return self.classifier(x)
