import torch
import torch.nn as nn
from .libary.model import PointTransformerClassifier
from modules.trainings_utils import NUM_CLASSES

class PointTransformerFactory:
    def build_model(self, config, device):
        return PointTransformerClassifier(NUM_CLASSES).to(device)

    def prepare_finetune(self, model, finetune_path, device, finetune_all_layers=False):
        model = self.load_model_from_checkpoint(model, finetune_path, device)
        if not finetune_all_layers:
            for name, param in model.named_parameters():
                if "classifier.3" not in name:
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