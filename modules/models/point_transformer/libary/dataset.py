from torch.utils.data import Dataset
from pathlib import Path
import numpy as np
import torch
import open3d as o3d

class UniversalDataset(Dataset):
    def __init__(
        self,
        base_dir,
        split=None,
        class_map=None,
        num_points=1024,
        transform=None
    ):
        self.transform = transform
        self.num_points = num_points
        self.samples = []
        self.labels = []
        self.class_map = class_map

        base_path = Path(base_dir)
        if split:
            base_path = base_path / split

        for class_name, label in self.class_map.items():
            class_dir = base_path / class_name
            if not class_dir.exists():
                print(f"[WARN] Missing directory: {class_dir}")
                continue

            for ply_file in class_dir.glob("*.ply"):
                self.samples.append(ply_file)
                self.labels.append(label)

        assert len(self.samples) > 0, f"No .ply files found in {base_path}"

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        file_path = self.samples[idx]
        label = self.labels[idx]

        # --- Load point cloud ---
        pcd = o3d.io.read_point_cloud(str(file_path))
        points = np.asarray(pcd.points, dtype=np.float32)

        if points.shape[0] == 0:
            raise ValueError(f"Empty point cloud: {file_path}")

        # --- Normalize ---
        points = self.normalize(points)

        # --- Sample / Pad to fixed N ---
        points = self.sample_points(points, self.num_points)

        # --- To torch ---
        points = torch.from_numpy(points)  # (N, 3)
        label = torch.tensor(label, dtype=torch.long)

        if self.transform:
            points = self.transform(points)

        return points, label

    @staticmethod
    def normalize(points):
        # Center
        centroid = np.mean(points, axis=0)
        points = points - centroid

        # Scale to unit sphere
        scale = np.max(np.linalg.norm(points, axis=1))
        points = points / scale
        return points

    @staticmethod
    def sample_points(points, num_points):
        N = points.shape[0]

        if N >= num_points:
            idx = np.random.choice(N, num_points, replace=False)
        else:
            idx = np.random.choice(N, num_points, replace=True)

        return points[idx]
