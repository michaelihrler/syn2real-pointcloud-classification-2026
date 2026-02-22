import torch
from rich.progress import (
    Progress,
    BarColumn,
    TextColumn,
    TimeElapsedColumn,
    TimeRemainingColumn,
)
from modules.trainings_utils import evaluate_predictions
from torch.nn import CrossEntropyLoss

class BaseTrainer:
    def __init__(self, model_factory, config, device, logger):
        self.device = device
        self.config = config
        self.logger = logger
        self.model_factory = model_factory
        self.model = model_factory.build_model(config, device)
        if config["finetuning_path"]:
            self.model = model_factory.prepare_finetune(self.model, config["finetuning_path"], device, config["finetune_all_layers"])
        self.criterion = CrossEntropyLoss().to(device)

        self.optimizer = torch.optim.Adam(
            self.model.parameters(),
            lr=config["learning_rate"],
            weight_decay=config["weight_decay"],
        )

    def train_epoch(self, loader, epoch_idx=None):
        self.model.train()

        total_loss = 0.0
        all_preds = []
        all_targets = []

        progress = Progress(
            TextColumn(f"[bold blue]Epoch {epoch_idx} [Train]"),
            BarColumn(),
            TextColumn("{task.percentage:>3.0f}%"),
            TimeRemainingColumn(),
        )

        with progress:
            task = progress.add_task("train", total=len(loader))

            for points, targets in loader:
                points = points.to(self.device)
                targets = targets.to(self.device).long()

                self.optimizer.zero_grad()

                out = self.model(points)
                preds = out[0] if isinstance(out, tuple) else out

                loss = self.criterion(preds, targets)
                loss.backward()
                self.optimizer.step()

                total_loss += loss.item()

                all_preds.extend(preds.argmax(1).cpu().numpy())
                all_targets.extend(targets.cpu().numpy())

                progress.update(task, advance=1)

        acc, _, precision, recall, f1, _ = evaluate_predictions(
            all_preds,
            all_targets,
            self.config["num_classes"],
        )

        return {
            "loss": total_loss / len(loader),
            "acc": acc,
            "precision": precision,
            "recall": recall,
            "f1": f1,
        }

    def validate(self, loader, epoch_idx=None, is_test=False):
        self.model.eval()

        total_loss = 0.0
        all_preds = []
        all_targets = []

        # Choose color and label based on test/validation
        bar_color = "bold red" if is_test else "bold magenta"
        bar_label = "Test" if is_test else "Val"

        progress = Progress(
            TextColumn(f"[{bar_color}]Epoch {epoch_idx if epoch_idx else ''} [{bar_label}]"),
            BarColumn(),
            TextColumn("{task.percentage:>3.0f}%"),
            TimeRemainingColumn(),
        )

        with torch.no_grad(), progress:
            task = progress.add_task(bar_label.lower(), total=len(loader))

            for points, targets in loader:
                points = points.to(self.device)
                targets = targets.to(self.device).long()

                out = self.model(points)
                preds = out[0] if isinstance(out, tuple) else out

                loss = self.criterion(preds, targets)
                total_loss += loss.item()

                all_preds.extend(preds.argmax(1).cpu().numpy())
                all_targets.extend(targets.cpu().numpy())

                progress.update(task, advance=1)

        acc, _, precision, recall, f1, _ = evaluate_predictions(
            all_preds,
            all_targets,
            self.config["num_classes"],
        )

        return {
            "loss": total_loss / len(loader),
            "acc": acc,
            "precision": precision,
            "recall": recall,
            "f1": f1,
        }
    
    def load_model_from_checkpoint(self, checkpoint):
        self.model = self.model_factory.load_model_from_checkpoint(self.model, checkpoint, self.device)
