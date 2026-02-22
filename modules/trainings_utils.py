import os
import json
import logging
import matplotlib.pyplot as plt
import numpy as np
import torch
from rich.logging import RichHandler
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from pathlib import Path
import open3d as o3d
import torch
from torch.utils.data import Dataset
from modules.config import DATA_DIR, REPORT_DIR
import datetime

CLASSES = {"cone": 0, "car": 1, "barrier":2, "boat":3, "dog":4, "frog":5, "jet":6, "locomotive":7, "shark":8, "truck":9}
NUM_CLASSES = len(CLASSES)


def build_experiment_dir(args):
    timestamp = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")

    experiment_dir = os.path.join(
        REPORT_DIR,
        args.model,
        timestamp,
    )

    os.makedirs(experiment_dir, exist_ok=True)
    return experiment_dir


def setup_logger(log_dir: str, name: str = "rich") -> logging.Logger:
    os.makedirs(log_dir, exist_ok=True)
    logging.basicConfig(
        level="INFO", format="%(message)s", datefmt="[%X]", handlers=[RichHandler()]
    )
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    formatter = logging.Formatter("%(asctime)s - %(levelname)s - %(message)s")
    file_handler = logging.FileHandler(os.path.join(log_dir, "training.log"))
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)
    return logger


def evaluate_predictions(all_preds, all_targets, num_classes: int):
    if len(all_targets) == 0:
        return 0.0, 0.0, 0.0, 0.0, 0.0, {}

    all_preds = np.array(all_preds)
    all_targets = np.array(all_targets)

    instance_acc = accuracy_score(all_targets, all_preds)
    precision = precision_score(all_targets, all_preds, average='macro', zero_division=0)
    recall = recall_score(all_targets, all_preds, average='macro', zero_division=0)
    f1 = f1_score(all_targets, all_preds, average='macro', zero_division=0)

    reverse_classes = {v: k for k, v in CLASSES.items()}
    class_accuracies = {}
    for i in range(num_classes):
        class_indices = all_targets == i
        if np.sum(class_indices) > 0:
            class_acc = np.mean(all_preds[class_indices] == all_targets[class_indices])
            class_accuracies[reverse_classes.get(i, f"Class_{i}")] = class_acc

    class_acc_mean = np.mean(list(class_accuracies.values())) if class_accuracies else 0.0

    return instance_acc, class_acc_mean, precision, recall, f1, class_accuracies


def save_test_results(results: dict, experiment_dir: str):
    with open(os.path.join(experiment_dir, "final_metrics.json"), "w") as f:
        json.dump(results, f, indent=4)


def plot_curves(train_acc, val_acc, train_loss, val_loss, experiment_dir: str):
    if train_acc and val_acc:
        plt.figure(figsize=(10, 5))
        plt.plot(train_acc, label="Train Accuracy")
        plt.plot(val_acc, label="Validation Accuracy")
        plt.xlabel("Epoch")
        plt.ylabel("Accuracy (%)")
        plt.title("Training and Validation Accuracy")
        plt.legend()
        plt.grid(True)
        plt.savefig(os.path.join(experiment_dir, "accuracy_plot.png"))

        plt.figure(figsize=(10, 5))
        plt.plot(train_loss, label="Train Loss")
        plt.plot(val_loss, label="Validation Loss")
        plt.xlabel("Epoch")
        plt.ylabel("Loss")
        plt.title("Training and Validation Loss")
        plt.legend()
        plt.grid(True)
        plt.savefig(os.path.join(experiment_dir, "loss_plot.png"))


def get_device() -> torch.device:
    #    return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device("cpu")


def preprocess_pointcloud(points):
    num_points = 300
    if points.shape[0] == 0:
        raise ValueError("Empty point cloud passed to preprocessing.")

    # Zentrieren
    centroid = np.mean(points, axis=0)
    points = points - centroid

    # Normalisieren
    m = np.max(np.linalg.norm(points, axis=1))
    if m > 0:
        points = points / m

    # Sampling
    if points.shape[0] >= num_points:
        idxs = np.random.choice(points.shape[0], num_points, replace=False)
        points = points[idxs]
    else:
        pad = np.random.choice(
            points.shape[0], num_points - points.shape[0], replace=True
        )
        jitter = np.random.normal(scale=0.01, size=(num_points - points.shape[0], 3))
        points = np.vstack([points, points[pad] + jitter])

    # Tensor-Form (3, N) <-- Batch wird im Training hinzugefügt
    points = torch.from_numpy(points).float().transpose(0, 1)
    return points


# UniversalDataset loads data from a directory structure (split=train,test,None)
from torch.utils.data import Dataset
from pathlib import Path
import numpy as np
import torch
import open3d as o3d
from modules.trainings_utils import preprocess_pointcloud 

class UniversalDataset(Dataset):
    def __init__(self, base_dir, model_type, split=None, class_map=None, num_points=1024, transform=None):
        self.transform = transform
        self.num_points = num_points
        self.model_type = model_type.lower()
        self.samples = []
        self.labels = []
        self.class_map = class_map

        base_path = Path(base_dir)
        if split:
            base_path = base_path / split

        # Preload all file paths and labels
        for class_name, label in self.class_map.items():
            class_dir = base_path / class_name
            if not class_dir.exists():
                print(f"[WARN] Missing directory: {class_dir}")
                continue
            ply_files = list(class_dir.glob("*.ply"))
            self.samples.extend(ply_files)
            self.labels.extend([label] * len(ply_files))

        assert len(self.samples) > 0, f"No .ply files found in {base_path}"

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        file_path = self.samples[idx]
        label = self.labels[idx]

        # Load point cloud
        pcd = o3d.io.read_point_cloud(str(file_path))
        points = np.asarray(pcd.points, dtype=np.float32)
        if points.shape[0] == 0:
            raise ValueError(f"Empty point cloud: {file_path}")

        # Preprocess per model
        if self.model_type == "pointtransformer":
            points = self._pt_preprocess(points)  # returns (num_points, 3) tensor
        elif self.model_type == "dgcnn":
            points = preprocess_pointcloud(points)  # already (3, N) tensor
        elif self.model_type == "pointnetpp":
            points = self._pp_preprocess(points)    # returns (3, num_points) tensor
        else:
            raise ValueError(f"Unknown model_type: {self.model_type}")

        label = torch.tensor(label, dtype=torch.long)
        if self.transform:
            points = self.transform(points)

        return points, label

    # --- PointNet++ preprocessing ---
    def _pp_preprocess(self, points):
        # Center
        points = points - points.mean(axis=0)
        # Normalize
        scale = np.linalg.norm(points, axis=1).max()
        if scale > 0:
            points /= scale
        # Sample to num_points
        N = points.shape[0]
        if N >= self.num_points:
            idxs = np.random.choice(N, self.num_points, replace=False)
        else:
            idxs = np.random.choice(N, self.num_points, replace=True)
        points = points[idxs]  # (num_points, 3)
        # Convert to tensor and transpose for PointNet++ (3, num_points)
        return torch.from_numpy(points).float().transpose(0, 1)

    # --- PointTransformer preprocessing ---
    def _pt_preprocess(self, points):
        points = points - points.mean(axis=0)
        scale = np.linalg.norm(points, axis=1).max()
        if scale > 0:
            points /= scale
        N = points.shape[0]
        if N >= self.num_points:
            idxs = np.random.choice(N, self.num_points, replace=False)
        else:
            idxs = np.random.choice(N, self.num_points, replace=True)
        points = points[idxs]  # (num_points, 3)
        return torch.from_numpy(points).float()  # keep (num_points, 3)
