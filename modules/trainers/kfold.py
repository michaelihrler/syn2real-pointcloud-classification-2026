import torch
from sklearn.model_selection import KFold
from torch.utils.data import DataLoader, Subset
from modules.trainers.single_run import run_single
from modules.trainers.base import BaseTrainer


def run_kfold(model_factory, dataset, config, device, logger):
    k_folds = config.get("k_folds", 5)
    logger.info(f"Running {k_folds}-Fold Cross Validation...")

    kf = KFold(n_splits=k_folds, shuffle=True, random_state=42)

    best_trainer = None
    best_f1_overall = -1.0
    best_model_path = None

    for fold_idx, (train_idx, val_idx) in enumerate(kf.split(dataset), start=1):
        logger.info("=" * 50)
        logger.info(f"Fold {fold_idx}/{k_folds}")

        # Create trainer for this fold
        trainer = BaseTrainer(model_factory, config, device, logger)

        # Data loaders
        train_loader = DataLoader(
            Subset(dataset, train_idx),
            batch_size=config["batch_size"],
            shuffle=True,
        )
        val_loader = DataLoader(
            Subset(dataset, val_idx),
            batch_size=config["batch_size"],
            shuffle=False,
        )

        # Run training + validation for this fold
        checkpoint_path, best_f1 = run_single(trainer, train_loader, val_loader, logger)

        logger.info(f"Fold {fold_idx} Best F1: {best_f1:.4f}")

        # Keep the trainer for the fold with the best F1
        if best_f1 > best_f1_overall:
            best_f1_overall = best_f1
            best_trainer = trainer
            best_model_path = checkpoint_path

    logger.info("=" * 50)
    logger.info(f"Cross Validation Completed | Best F1: {best_f1_overall:.4f}")

    # Load the best model weights into the trainer
    checkpoint = torch.load(best_model_path, map_location=device)
    best_trainer.model.load_state_dict(checkpoint["model_state_dict"])

    # Return the trainer for the best fold
    return best_trainer, best_model_path

