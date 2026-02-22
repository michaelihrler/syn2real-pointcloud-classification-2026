import os
import torch

# Try to import Ray Tune; if not available, just skip reporting
try:
    from ray import tune
    _ray_tune_available = True
except ImportError:
    _ray_tune_available = False


def run_single(trainer, train_loader, val_loader, logger):
    """
    Runs a single training session, optionally reporting to Ray Tune
    if `config['use_hyperband']` is True.
    """
    config = trainer.config
    epochs = config["epochs"]
    patience = config.get("early_stopping_patience", 10)
    use_hyperband = config.get("use_hyperband", False)

    best_f1 = -1.0
    epochs_without_improvement = 0

    checkpoint_path = os.path.join(config["experiment_dir"], "best_model.pth")

    logger.info(f"Using device: {trainer.device}")

    for epoch in range(epochs):
        # --------------------
        # Training
        # --------------------
        train_metrics = trainer.train_epoch(train_loader, epoch_idx=epoch + 1)

        logger.info(
            f"Epoch {epoch + 1} | "
            f"Train Loss: {train_metrics['loss']:.4f} | "
            f"Train Acc: {train_metrics['acc']:.4f} | "
            f"Train Prec: {train_metrics['precision']:.4f} | "
            f"Train Rec: {train_metrics['recall']:.4f} | "
            f"Train F1: {train_metrics['f1']:.4f}"
        )

        # --------------------
        # Validation
        # --------------------
        val_metrics = trainer.validate(val_loader, epoch + 1)

        logger.info(
            f"Val Loss: {val_metrics['loss']:.4f} | "
            f"Val Acc: {val_metrics['acc']:.4f} | "
            f"Val Prec: {val_metrics['precision']:.4f} | "
            f"Val Rec: {val_metrics['recall']:.4f} | "
            f"Val F1: {val_metrics['f1']:.4f}"
        )

        # --------------------
        # Best model
        # --------------------
        if val_metrics["f1"] > best_f1:
            best_f1 = val_metrics["f1"]
            epochs_without_improvement = 0

            torch.save(
                {
                    "epoch": epoch + 1,
                    "model_state_dict": trainer.model.state_dict(),
                    "optimizer_state_dict": trainer.optimizer.state_dict(),
                    "best_f1": best_f1,
                },
                checkpoint_path,
            )

            logger.info(f"Saved best model (F1: {best_f1:.4f})")
        else:
            epochs_without_improvement += 1

        # --------------------
        # Early stopping
        # --------------------
        if epochs_without_improvement >= patience:
            logger.info("Early stopping triggered.")
            break

        # --------------------
        # Report to HyperBand/Tune
        # --------------------
        if use_hyperband and _ray_tune_available:
            # Send metrics to Tune for this epoch
            tune.report(
                train_loss=train_metrics["loss"],
                train_acc=train_metrics["acc"],
                train_f1=train_metrics["f1"],
                val_loss=val_metrics["loss"],
                val_acc=val_metrics["acc"],
                val_f1=val_metrics["f1"],
                epoch=epoch + 1,
            )

    return checkpoint_path, best_f1
