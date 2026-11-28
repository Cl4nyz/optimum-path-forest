import copy
import torch
from torch import nn
from . import runtime
from .training import Criterion, Resnet50, train_complete


class ProjectedResnet50(nn.Module):
    def __init__(self, model, nclasses, n_feat):
        super().__init__()

        self.backbone = copy.deepcopy(model)
        fc_in_size = self.backbone.fc.in_features
        self.backbone.fc = nn.Identity()

        proj_size = n_feat
        self.projector = nn.Linear(fc_in_size, proj_size)
        self.fc = nn.Linear(proj_size, nclasses)

    def forward(self, x):
        x = self.backbone(x)
        x = torch.flatten(x, 1)
        x = self.projector(x)
        return self.fc(x)


def createProjectedResnet50(model, nclasses, n_feat=64):
    pmodel = ProjectedResnet50(model, nclasses, n_feat)
    criterion = Criterion
    optimizer = torch.optim.Adam(pmodel.parameters(), lr=1e-4)
    return pmodel.to(device), criterion, optimizer


def build_features_and_labels(model, loader):
    model.eval()
    features = []
    labels = []
    with torch.no_grad():
        for batch in loader:
            ims, targets = batch
            ims = ims.to(device)
            feats = model.backbone(ims)
            feats = torch.flatten(feats, 1)
            feats = model.projector(feats)
            feats = torch.flatten(feats, 1)
            features.extend(feats.cpu())
            labels.extend(targets.cpu())
    X = torch.stack(features)
    Y = torch.tensor(labels)
    return X, Y


def get_model(mode, n_classes, ds_name, train_loader, val_loader, ckpt_path, rep_path):
    if mode == "finetune":
        model, criterion, optimizer = Resnet50(n_classes)
        if (ckpt_path / "final_state.pth").exists():
            weights = torch.load(ckpt_path / "final_state.pth", map_location=device, weights_only=True)
            model.load_state_dict(weights)
            print("Model loaded from memory")
        else:
            print("No weights found. Training")
            train_complete(model, criterion, optimizer, train_loader, val_loader, n_epochs=100, patience=5, ckpt_path=ckpt_path, report_path=rep_path)
    elif mode == "no-finetune":
        print("No finetuning. Using pretrained ResNet50 weights from ImageNet.")
        model, criterion, optimizer = Resnet50(n_classes)
    elif mode == "random-init":
        print("Running model with random initialization.")
        model, criterion, optimizer = Resnet50(n_classes, random_init=True)
    else:
        raise ValueError(f"Unknown mode: {mode}")
    return model, criterion, optimizer


def get_projected_model(mode, n_classes, n_feat, ds_name, train_loader, val_loader, ckpt_path, rep_path):
    model, *_ = Resnet50(n_classes)
    if mode == "finetune":
        weights = torch.load(ckpt_path / "final_state.pth", map_location=device, weights_only=True)
        model.load_state_dict(weights)

    pmodel, criterion, optimizer = createProjectedResnet50(model, n_classes, n_feat)
    del model

    if mode == "finetune":
        projected_ckpt_path = ckpt_path / "projections" / f"{n_feat}-features"
        projected_report_path = rep_path / f"{n_feat}-features"
        projected_ckpt_path.mkdir(parents=True, exist_ok=True)
        projected_report_path.mkdir(parents=True, exist_ok=True)
        final_state = projected_ckpt_path / "final_state.pth"
        if final_state.exists():
            weights = torch.load(final_state, map_location=device, weights_only=True)
            pmodel.load_state_dict(weights)
            print("Projected model loaded from memory")
        else:
            print("No projected weights found. Training")
            train_complete(
                pmodel,
                criterion,
                optimizer,
                train_loader,
                val_loader,
                n_epochs=60,
                patience=4,
                ckpt_path=projected_ckpt_path,
                report_path=projected_report_path,
            )
    return pmodel, criterion, optimizer

