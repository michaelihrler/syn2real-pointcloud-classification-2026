import torch
import torch.nn as nn
from modules.trainings_utils import NUM_CLASSES
from .libary.Model import DGCNN


class DGCNNFactory:
    def build_model(self, config, device):
        class Args:
            k = 20
            emb_dims = 1024
            dropout = 0.5
        return DGCNN(Args(), output_channels=NUM_CLASSES).to(device)

    def prepare_finetune(self, model, finetune_path, device, finetune_all_layers=False):
        model = self.load_model_from_checkpoint(model, finetune_path, device)
        # Freeze all except last linear layer (linear3)
        if not finetune_all_layers:
            for name, param in model.named_parameters():
                if "linear3" not in name:
                    param.requires_grad = False
        return model
    
    def load_model_from_checkpoint(self, model, checkpoint, device):
        ckpt = torch.load(checkpoint, map_location=device)
        state_dict = ckpt["model_state_dict"]
        model.load_state_dict(state_dict, strict=True)
        model.to(device)
        return model


    def get_loss(self, device):
        return nn.CrossEntropyLoss().to(device)
