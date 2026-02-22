import torch
from .libary.pointnet.msg import PointNet as MSG
from .libary.pointnet.ssg import PointNet as SSG
from modules.trainings_utils import NUM_CLASSES
import torch.nn as nn

class PointNetPPFactory:
    def build_model(self, config, device):
        architecture = config.get("architecture", "ssg")
        if architecture == "msg":
            model = MSG(num_classes=NUM_CLASSES)
        else:
            model = SSG(num_classes=NUM_CLASSES)

        model.to(device)

        return model

    def prepare_finetune(self, model, finetune_path, device, finetune_all_layers=False):
        self.model = self.load_model_from_checkpoint(model, finetune_path, device)
        # Freeze all except last linear layer (fc3)
        if not finetune_all_layers:
            for name, param in model.named_parameters():
                if "fc3" not in name:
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