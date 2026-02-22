import argparse
from modules.registry_models import MODEL_REGISTRY
from modules.trainers.single_run import run_single
from modules.trainers.kfold import run_kfold
from modules.trainings_utils import get_device
from modules.trainings_utils import UniversalDataset, CLASSES, NUM_CLASSES, setup_logger, build_experiment_dir
from modules.config import DATA_DIR
from torch.utils.data import DataLoader
import os
from modules.trainers.base import BaseTrainer
from ray import tune
from ray.tune.schedulers import HyperBandScheduler
import ray
from modules.tuning.hyperband import hyperband_objective
import numpy as np

# -------------------------------
# Arguments
# -------------------------------
parser = argparse.ArgumentParser()
parser.add_argument("--model", choices=["pointnetpp", "dgcnn", "pointtransformer"], required=True)
parser.add_argument("--architecture", choices=["msg", "ssg"])
parser.add_argument("--use_kfold", action="store_true")
parser.add_argument("--dataset_train", type=str, default="MiniSchanzSyn")
parser.add_argument("--dataset_val", type=str, default="MiniSchanzTrain20")
parser.add_argument("--dataset_test", type=str, default="MiniSchanzEval")
parser.add_argument("--epochs", type=int, default=500)
parser.add_argument("--batch_size", type=int, default=16)
parser.add_argument("--learning_rate", type=float, default=1e-4)
parser.add_argument("--weight_decay", type=float, default=1e-4)
parser.add_argument("--early_stopping_patience", type=int, default=30)
parser.add_argument("--k_folds", type=int, default=3)
parser.add_argument("--use_hyperband", action="store_true")
parser.add_argument("--num_samples", type=int, default=10)
parser.add_argument("--num_cpus", type=int, default=14)
parser.add_argument("--num_gpus", type=int, default=0)
parser.add_argument("--finetuning_path", type=str)
parser.add_argument("--finetune_all_layers", type=bool, default=False)
parser.add_argument("--evaluation_path")
parser.add_argument("--num_runs", type=int, default=10)
args = parser.parse_args()

device = get_device()
config = vars(args)
config["num_classes"] = NUM_CLASSES
factory = MODEL_REGISTRY[args.model]()
config["experiment_dir"] = build_experiment_dir(args)
logger = setup_logger(config["experiment_dir"])
logger.info(f'Using experiment dir: {config["experiment_dir"]}')

# -------------------------------
# Log configuration
# -------------------------------
logger.info("=== Experiment Configuration ===")
if args.finetuning_path:
    logger.info("=== Finetuning ===")
    logger.info(f"Mode All Layers: {args.finetune_all_layers}")
logger.info(f"Model: {args.model}")
if args.model == "pointnetpp" and args.architecture:
    logger.info(f"Architecture: {args.architecture}")
logger.info(f"Device: {device}")
logger.info(f"Training dataset: {args.dataset_train}")
logger.info(f"Validation dataset: {args.dataset_val}")
logger.info(f"Test dataset: {args.dataset_test}")
logger.info(f"Batch size: {args.batch_size}")
logger.info(f"Epochs: {args.epochs}")
logger.info(f"Learning rate: {args.learning_rate}")
logger.info(f"Weight decay: {args.weight_decay}")
logger.info(f"Early stopping patience: {args.early_stopping_patience}")
logger.info(f"k-Folds: {args.k_folds} | Use k-Fold: {args.use_kfold}")
logger.info(f"Hyperband: {args.use_hyperband} | Num samples: {args.num_samples}")
logger.info(f"Num CPUs: {args.num_cpus}, Num GPUs: {args.num_gpus}")
logger.info(f"Number of classes: {NUM_CLASSES}")
logger.info(f"Number of repeated runs: {args.num_runs}")
logger.info("===============================")

# -------------------------------
# Hyperband (run once)
# -------------------------------
if args.use_hyperband:
    ray.init(num_cpus=args.num_cpus, num_gpus=args.num_gpus)
    search_space = {
        "model": args.model,
        "architecture": args.architecture,
        "use_kfold": args.use_kfold,
        "device": device,
        "learning_rate": tune.choice([1e-5, 5e-5, 1e-4, 5e-4, 1e-3]),
        "weight_decay": tune.choice([0, 1e-6, 1e-5, 1e-4, 1e-3]),
        "batch_size": tune.choice([8, 16, 32, 64]),
        "epochs": args.epochs,
        "early_stopping_patience": args.early_stopping_patience,
        "k_folds": args.k_folds,
        "num_classes": NUM_CLASSES,
        "dataset_train": os.path.join(DATA_DIR, args.dataset_train),
        "dataset_val": os.path.join(DATA_DIR, args.dataset_val),
        "finetuning_path": args.finetuning_path if args.finetuning_path else None,
        "finetune_all_layers": args.finetune_all_layers
    }
    scheduler = HyperBandScheduler(time_attr="training_iteration", metric="f1", mode="max", max_t=args.epochs)
    analysis = tune.run(hyperband_objective, config=search_space, num_samples=args.num_samples,
                        scheduler=scheduler, resources_per_trial={"cpu": 2, "gpu": 0},
                        storage_path=config["experiment_dir"], name=f"{args.model}_hyperband",
                        trial_dirname_creator=lambda trial: f"trial_{trial.trial_id}")
    best_config = analysis.get_best_config(metric="f1", mode="max")
    logger.info("=== BEST HYPERPARAMETERS ===")
    for k, v in best_config.items():
        logger.info(f"{k}: {v}")
    ray.shutdown()
    config.update(best_config)

# -------------------------------
# Helper functions
# -------------------------------
def get_dataloader(dataset_name, batch_size, model_type, shuffle=False):
    dataset = UniversalDataset(base_dir=os.path.join(DATA_DIR, dataset_name),
                               class_map=CLASSES,
                               model_type=model_type)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)

def evaluate_model(trainer):
    test_loader = get_dataloader(args.dataset_test, args.batch_size, args.model)
    metrics = trainer.validate(test_loader, is_test=True)
    return metrics

def train_run(run_idx):
    logger.info(f"=== RUN {run_idx+1}/{args.num_runs} ===")
    train_loader = get_dataloader(args.dataset_train, args.batch_size, args.model, shuffle=True)

    if args.use_kfold:
        trainer, checkpoint_path = run_kfold(factory, train_loader.dataset, config, device, logger)
        trainer.load_model_from_checkpoint(checkpoint_path)
    else:
        val_loader = get_dataloader(args.dataset_val, args.batch_size, args.model)
        trainer = BaseTrainer(factory, config, device, logger)
        checkpoint_path, _ = run_single(trainer, train_loader, val_loader, logger)
        trainer.load_model_from_checkpoint(checkpoint_path)

    metrics = evaluate_model(trainer)
    logger.info(
        f"Run {run_idx+1} | Loss: {metrics['loss']:.4f} | Acc: {metrics['acc']:.4f} | "
        f"Prec: {metrics['precision']:.4f} | Rec: {metrics['recall']:.4f} | F1: {metrics['f1']:.4f}"
    )
    return metrics

def aggregate_metrics(metrics_list):
    aggregated = {}
    for key in metrics_list[0].keys():
        values = [m[key] for m in metrics_list]
        aggregated[key] = (np.mean(values), np.std(values))
    return aggregated

# -------------------------------
# Main logic
# -------------------------------
all_test_metrics = []

if args.evaluation_path:
    logger.info(f"=== EVALUATION ONLY: {args.evaluation_path} ===")
    trainer = BaseTrainer(factory, config, device, logger)
    trainer.load_model_from_checkpoint(args.evaluation_path)
    metrics = evaluate_model(trainer)
    all_test_metrics.append(metrics)
    logger.info(
        f"Loss: {metrics['loss']:.4f} | Acc: {metrics['acc']:.4f} | "
        f"Prec: {metrics['precision']:.4f} | Rec: {metrics['recall']:.4f} | F1: {metrics['f1']:.4f}"
    )
else:
    for run_idx in range(args.num_runs):
        metrics = train_run(run_idx)
        all_test_metrics.append(metrics)

# -------------------------------
# Aggregate results
# -------------------------------
aggregated = aggregate_metrics(all_test_metrics)
logger.info("=== FINAL TEST RESULTS (Mean ± Std) ===")
for key, (mean, std) in aggregated.items():
    logger.info(f"{key.upper()}: {mean:.4f} ± {std:.4f}")
