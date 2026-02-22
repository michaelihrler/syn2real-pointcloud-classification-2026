from ray import tune
import torch
from modules.trainers.base import BaseTrainer
from modules.trainers.single_run import run_single
from modules.trainers.kfold import run_kfold
from modules.registry_models import MODEL_REGISTRY
from modules.trainings_utils import setup_logger
from modules.trainings_utils import UniversalDataset, CLASSES, NUM_CLASSES
from torch.utils.data import random_split, DataLoader

def hyperband_objective(config):
    device = config["device"]
    trial_dir = tune.get_context().get_trial_dir()
    logger = setup_logger(trial_dir)
    config['experiment_dir']=trial_dir
    factory = MODEL_REGISTRY[config["model"]]()
    config["report_to_tune"] = True

    train_dataset   = UniversalDataset(config["dataset_train"],  class_map=CLASSES, model_type=config["model"])

    if config["use_kfold"]:
        n_total = len(train_dataset.samples)
        k = config["k_folds"]

        if k == 2:
            n_train = n_total // 2
            n_val = n_total - n_train
        elif k == 3:
            n_train = (2 * n_total) // 3
            n_val = n_total - n_train
        else:
            n_train = int((k-1)/k * n_total)
            n_val = n_total - n_train

        # Split dataset
        split_seed = 42
        generator = torch.Generator().manual_seed(split_seed)
        train_subset, val_subset = random_split(train_dataset, [n_train, n_val], generator=generator)

        # Create loaders using batch size from config (works for hyperband too!)
        train_loader = DataLoader(train_subset, batch_size=config["batch_size"], shuffle=True)
        val_loader = DataLoader(val_subset, batch_size=config["batch_size"])
    else:
        train_loader = DataLoader(train_dataset, batch_size=config["batch_size"], shuffle=True)
        val_dataset   = UniversalDataset(config["dataset_val"],  class_map=CLASSES, model_type=config["model"])
        val_loader = DataLoader(val_dataset, batch_size=config["batch_size"], shuffle=True)
    trainer = BaseTrainer(factory, config, device, logger)
    _, score = run_single(trainer, train_loader, val_loader, logger)
    tune.report({"f1": score})
