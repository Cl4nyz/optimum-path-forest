import copy, json
from pathlib import Path
from typing import Tuple
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import torch
from torch import nn
from sklearn.metrics import cohen_kappa_score
from tqdm import tqdm
from torchvision import models
from torchvision.models import ResNet50_Weights
from . import runtime


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def Criterion(preds, targets):
    ce = nn.CrossEntropyLoss().to(device)
    loss = ce(preds, targets.squeeze().long())
    _, predicted = torch.max(preds, 1)
    acc = (predicted == targets).float().mean()
    kappa = cohen_kappa_score(targets.cpu().numpy(), predicted.cpu().numpy())
    return loss, acc, kappa


def Resnet50(nclasses, random_init=False) -> Tuple[nn.Module, nn.Module, torch.optim.Optimizer]:
    if random_init:
        model = models.resnet50(weights=None)
    else:
        model = models.resnet50(weights=ResNet50_Weights.IMAGENET1K_V1)
    model.fc = nn.Linear(model.fc.in_features, nclasses)
    criterion = Criterion
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
    return model.to(device), criterion, optimizer


def plot_history(train, validation, title=None):
    plt.figure(figsize=(15, 5))
    metrics = ["loss", "acc", "kappa"]
    titles = ["Loss Curves", "Accuracy Curves", "Kappa Curves"]
    labels = ["Train", "Validation"]

    for i, metric in enumerate(metrics):
        plt.subplot(1, 3, i + 1)
        plt.plot(train[metric], label=f"{labels[0]} {metric.capitalize()}")
        plt.plot(validation[metric], label=f"{labels[1]} {metric.capitalize()}")
        plt.title(titles[i])
        plt.xlabel("Epoch")
        plt.ylabel(metric.capitalize())
        plt.legend()
        plt.grid()

    if title is not None:
        plt.suptitle(title)
    plt.tight_layout()
    plt.show()


def train_batch(model, data, optimizer, criterion):
    model.train()
    ims, targets = data
    ims, targets = ims.to(device), targets.to(device)
    logits = model(ims)
    loss, acc, kappa = criterion(logits, targets)
    loss.backward()
    optimizer.step()
    optimizer.zero_grad()
    return loss.item(), acc.item(), kappa


def validate_batch(model, data, criterion, device):
    model.eval()
    ims, targets = data
    ims, targets = ims.to(device), targets.to(device)
    preds = model(ims)
    loss, acc, kappa = criterion(preds, targets)
    return loss.item(), acc.item(), kappa


def train_complete(
    model,
    criterion,
    optimizer,
    train_loader,
    validation_loader,
    n_epochs=100,
    patience=10,
    min_delta=1e-6,
    print_every=1,
    ckpt_path=None,
    report_path=None,
    # model_name="resnet50"
):
    train = {"loss": [], "acc": [], "kappa": []}
    validation = {"loss": [], "acc": [], "kappa": []}

    def run_epoch(loader, step_fn, desc):
        total_loss = total_acc = total_kappa = n_samples = 0

        progress = tqdm(loader, desc=desc, leave=False, disable=True)
        for batch in progress:
            loss, acc, kappa = step_fn(batch)

            progress.set_description(
                f"Loss: {loss:.4f}, Acc: {acc:.4f}, Kappa: {kappa:.4f}"
            )

            batch_size = batch[0].size(0)

            total_loss += loss * batch_size
            total_acc += acc * batch_size
            total_kappa += kappa * batch_size
            n_samples += batch_size

        return {"loss": total_loss / n_samples, "acc": total_acc / n_samples, "kappa": total_kappa / n_samples}

    best_loss = float("inf")
    best_state = None
    epochs_without_improvement = 0

    if (report_path / f"best_state.json").exists():
        with open(report_path / f"best_state.json") as f:
            metadata = json.load(f)
            next_epoch = metadata["last_epoch"] + 1
            best_loss = metadata["val_loss"]
            print(f"Resuming training from epoch {next_epoch} with best loss {best_loss}")
            print(f"Best loss loaded from report: {best_loss:.4f}")

    if (ckpt_path / f"best_state.pth").exists():
        best_state = torch.load(ckpt_path / f"best_state.pth", map_location=device, weights_only=True)
        model.load_state_dict(best_state)
        print(f"Best model loaded from checkpoint")

    # TODO: Guarantee csv is saved anyway even if train breaks
    print(f"Path: {report_path}")
    if (report_path / f"training_report.csv").exists():
        history_df = pd.read_csv(report_path / f"training_report.csv")
        train["loss"] = history_df["train_loss"].tolist()
        train["acc"] = history_df["train_acc"].tolist()
        train["kappa"] = history_df["train_kappa"].tolist()
        validation["loss"] = history_df["val_loss"].tolist()
        validation["acc"] = history_df["val_acc"].tolist()
        validation["kappa"] = history_df["val_kappa"].tolist()

    else:
        next_epoch = 0
        print("No previous training found. Starting from scratch.")

    for epoch in range(next_epoch, n_epochs):
        if (epoch + 1) % print_every == 0 or epoch == n_epochs - 1:
            print(f"Epoch {epoch + 1}/{n_epochs} | ", end="")
        train_metrics = run_epoch(
            train_loader,
            lambda batch: train_batch(model, batch, optimizer, criterion),
            f"Train {epoch + 1}/{n_epochs}",
        )

        val_metrics = run_epoch(
            validation_loader,
            lambda batch: validate_batch(model, batch, criterion, device),
            f"Validation {epoch + 1}/{n_epochs}",
        )

        for key in train:
            train[key].append(train_metrics[key])
            validation[key].append(val_metrics[key])

        if (epoch + 1) % print_every == 0 or epoch == n_epochs - 1:
            print(f"Train Loss: {train_metrics['loss']:.4f}, Acc: {train_metrics['acc']:.4f}, Kappa: {train_metrics['kappa']:.4f} | "
                f"Val Loss: {val_metrics['loss']:.4f}, Acc: {val_metrics['acc']:.4f}, Kappa: {val_metrics['kappa']:.4f}"
            )

        if val_metrics["loss"] < best_loss - min_delta:
            best_loss = val_metrics["loss"]
            best_state = copy.deepcopy(model.state_dict())
            # save the best model state to a file
            if ckpt_path is not None:
                torch.save(best_state, ckpt_path / f"best_state.pth")
                # Save metadata about the best epoch
                metadata = {
                    "last_epoch": epoch,
                    "train_loss": train_metrics["loss"],
                    "train_acc": train_metrics["acc"],
                    "train_kappa": train_metrics["kappa"],
                    "val_loss": val_metrics["loss"],
                    "val_acc": val_metrics["acc"],
                    "val_kappa": val_metrics["kappa"],
                }
                with open(report_path / f"best_state.json", "w") as f:
                    json.dump(metadata, f, indent=4)
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1

        if epochs_without_improvement >= patience:
            break

    if best_state is not None:
        weights = torch.load(ckpt_path / f"best_state.pth", map_location=device, weights_only=True)
        model.load_state_dict(weights)

    torch.save(model.state_dict(), ckpt_path / f"final_state.pth")

    if report_path is not None:
        df = pd.DataFrame(
            {
                "train_loss": train["loss"],
                "train_acc": train["acc"],
                "train_kappa": train["kappa"],
                "val_loss": validation["loss"],
                "val_acc": validation["acc"],
                "val_kappa": validation["kappa"],
            }
        )        
        df.to_csv(report_path / f"training_report.csv", index=False)

        plot_history(train, validation, title="Training and Validation Metrics")


def test_eval(model, test_loader, criterion, report_path=None):
    loader = tqdm(test_loader, desc="Testing", leave=False)
    total_test_loss = total_test_acc = total_test_kappa = n_samples = 0
    for batch in loader:
        test_loss, test_acc, test_kappa = validate_batch(model, batch, criterion, device)
        loader.set_description(f"Test Loss: {test_loss:.4f}, Test Acc: {test_acc:.4f}, Test Kappa: {test_kappa:.4f}")
        total_test_loss += test_loss * batch[0].size(0)
        total_test_acc += test_acc * batch[0].size(0)
        total_test_kappa += test_kappa * batch[0].size(0)
        n_samples += batch[0].size(0)
    loss = total_test_loss / n_samples
    acc = total_test_acc / n_samples
    kappa = total_test_kappa / n_samples
    df = pd.DataFrame(
        {
            "test_loss": [loss],
            "test_acc": [acc],
            "test_kappa": [kappa],
        }
    )
    if report_path is not None:
        df.to_csv(report_path / f"test_report.csv", index=False)

