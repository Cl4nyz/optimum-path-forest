from pathlib import Path
from torch.utils.data import DataLoader
import torch
import pandas as pd
from . import runtime
from .data import DATASET_LOADERS
from .models import build_features_and_labels, get_model, get_projected_model
from .training import test_eval


def prepare_feature_splits(mode, ds_name, n_feat):
    """Load one dataset/model configuration and return projected train/test features and labels."""
    loader = DATASET_CONFIGS[ds_name]["loader"]
    train_ds, val_ds, test_ds, n_classes = loader()
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=N_WORKERS)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=N_WORKERS) if val_ds is not None else None
    test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=N_WORKERS)

    rep_path = REPORTS_PATH / mode / ds_name
    rep_path.mkdir(parents=True, exist_ok=True)
    ckpt_path = CHECKPOINTS_PATH / ds_name
    ckpt_path.mkdir(parents=True, exist_ok=True)

    model, criterion, optimizer = get_model(
        mode, n_classes, ds_name, train_loader, val_loader, ckpt_path, rep_path
    )
    test_report = rep_path / "test_report.csv"
    if not test_report.exists():
        test_eval(model, test_loader, criterion, report_path=rep_path)

    projected_ckpt_path = ckpt_path / "projections"
    projected_ckpt_path.mkdir(parents=True, exist_ok=True)
    projected_report_path = rep_path / "projections"
    projected_report_path.mkdir(parents=True, exist_ok=True)
    local_ckpt_path = projected_ckpt_path / f"{n_feat}-features"
    local_ckpt_path.mkdir(parents=True, exist_ok=True)
    local_report_path = projected_report_path / f"{n_feat}-features"
    local_report_path.mkdir(parents=True, exist_ok=True)

    pmodel, criterion, optimizer = get_projected_model(
        mode, n_classes, n_feat, ds_name, train_loader, val_loader, ckpt_path, projected_report_path
    )
    projected_test_report = local_report_path / "test_report.csv"
    if not projected_test_report.exists():
        test_eval(pmodel, test_loader, criterion, report_path=local_report_path)

    X_train, Y_train = build_features_and_labels(pmodel, train_loader)
    X_test, Y_test = build_features_and_labels(pmodel, test_loader)

    return {
        "X_train": X_train,
        "Y_train": Y_train,
        "X_test": X_test,
        "Y_test": Y_test,
        "report_path": local_report_path,
    }


def prepare_features(mode, ds_name, n_feat):
    """Backward-compatible wrapper that returns train features and labels only."""
    splits = prepare_feature_splits(mode, ds_name, n_feat)
    return splits["X_train"], splits["Y_train"], splits["report_path"]


def save_results(records, output_path):
    output_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(records).to_csv(output_path, index=False)
    print(f"Saved {len(records)} result rows to {output_path}")

