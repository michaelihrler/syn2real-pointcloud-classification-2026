import torch
from torch.utils.data import DataLoader
from modules.registry_models import MODEL_REGISTRY
from modules.trainings_utils import UniversalDataset, CLASSES, get_device, setup_logger
from modules.trainers.single_run import run_single
import os
import argparse

parser = argparse.ArgumentParser()
parser.add_argument("--model", choices=["pointnetpp", "dgcnn", "pointtransformer"], required=True)
parser.add_argument("--checkpoint", type=str, required=True, help="Path to pretrained model checkpoint")
parser.add_argument("--dataset_train", type=str, default="synthetic")
parser.add_argument("--dataset_val", type=str, default="finetune_val")
parser.add_argument("--batch_size", type=int, default=16)
parser.add_argument("--learning_rate", type=float, default=1e-4)
parser.add_argument("--weight_decay", type=float, default=1e-4)
parser.add_argument("--epochs", type=int, default=50)
parser.add_argument("--experiment_dir", type=str, required=True)
args = parser.parse_args()

device = get_device()
logger = setup_logger(args.experiment_dir)

# --- Load dataset ---
train_dataset = UniversalDataset(base_dir=args.dataset_train, class_map=CLASSES, model_type=args.model)
train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)
val_dataset = UniversalDataset(base_dir=args.dataset_val, class_map=CLASSES, model_type=args.model)
val_loader = DataLoader(val_dataset, batch_size=args.batch_size)

# --- Load model ---
model = MODEL_REGISTRY[args.model]()
model.to(device)

# Load checkpoint
checkpoint = torch.load(args.checkpoint, map_location=device)
model.load_state_dict(checkpoint["model_state_dict"])
logger.info(f"Loaded checkpoint from {args.checkpoint}")

# --- Freeze backbone layers, only train last MLP / classifier ---
for param in model.parameters():
    param.requires_grad = False

if hasattr(model, "fc"):
    for param in model.fc.parameters():
        param.requires_grad = True
elif hasattr(model, "classifier"):
    for param in model.classifier.parameters():
        param.requires_grad = True
else:
    logger.warning("Could not find classifier layer; check your model structure!")

# --- Create optimizer for only trainable params ---
optimizer = torch.optim.Adam(
    filter(lambda p: p.requires_grad, model.parameters()),
    lr=args.learning_rate,
    weight_decay=args.weight_decay
)

# --- Wrap in trainer (BaseTrainer or custom) ---
from modules.trainers.base import BaseTrainer
trainer = BaseTrainer(lambda: model, {"epochs": args.epochs, "experiment_dir": args.experiment_dir, 
                                      "learning_rate": args.learning_rate, 
                                      "weight_decay": args.weight_decay}, device, logger)

# Replace trainer's optimizer with our fine-tuning optimizer
trainer.optimizer = optimizer

# --- Run single training ---
checkpoint_path, best_f1 = run_single(trainer, train_loader, val_loader, logger)
logger.info(f"Fine-tuning done. Best F1: {best_f1}, checkpoint saved at {checkpoint_path}")
