import argparse
import os
import time
from typing import Tuple, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import transforms
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

import medmnist
from medmnist import INFO

from models.simple_cnn import SimpleCNN


def parse_args():
    parser = argparse.ArgumentParser(description="Train a CNN on MedMNIST")
    parser.add_argument("--dataset", type=str, default="breastmnist", help="MedMNIST dataset key (e.g., breastmnist, pathmnist, chestmnist)")
    parser.add_argument("--epochs", type=int, default=10, help="Number of training epochs")
    parser.add_argument("--batch-size", type=int, default=64, help="Batch size")
    parser.add_argument("--lr", type=float, default=1e-3, help="Learning rate")
    parser.add_argument("--save-dir", type=str, default="runs", help="Directory to save checkpoints")
    return parser.parse_args()


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def build_dataloaders(dataflag: str, batch_size: int) -> Tuple[DataLoader, DataLoader]:
    info = INFO[dataflag]
    DataClass = getattr(medmnist, info["python_class"])  # e.g., medmnist.BreastMNIST

    # Augment training data modestly; keep eval transform minimal
    train_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(degrees=15),
    ])
    eval_transform = transforms.Compose([
        transforms.ToTensor()
    ])

    train_ds = DataClass(split="train", transform=train_transform, download=True)
    val_ds = DataClass(split="val", transform=eval_transform, download=True)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0)
    return train_loader, val_loader


def select_loss(task: str, class_weights: Optional[torch.Tensor] = None) -> nn.Module:
    # task examples: 'multi-class', 'multi-label, binary-class'
    if "multi-label" in task:
        return nn.BCEWithLogitsLoss()
    return nn.CrossEntropyLoss(weight=class_weights)


def train_one_epoch(model, loader, criterion, optimizer, device, task):
    model.train()
    total_loss = 0.0
    all_preds = []
    all_targets = []

    for images, targets in loader:
        images = images.to(device)
        # targets shape can be (B) or (B, C);
        targets = targets.to(device).squeeze()

        optimizer.zero_grad()
        logits = model(images)
        if "multi-label" in task:
            targets_float = targets.float()
            loss = criterion(logits, targets_float)
            preds = torch.sigmoid(logits).detach().cpu().numpy()
        else:
            loss = criterion(logits, targets.long())
            preds = torch.softmax(logits, dim=1).detach().cpu().numpy()

        loss.backward()
        optimizer.step()
        total_loss += loss.item() * images.size(0)

        all_preds.append(preds)
        all_targets.append(targets.detach().cpu().numpy())

    avg_loss = total_loss / len(loader.dataset)
    y_pred = np.concatenate(all_preds, axis=0)
    y_true = np.concatenate(all_targets, axis=0)

    metrics = compute_metrics(y_true, y_pred, task)
    return avg_loss, metrics


@torch.no_grad()
def evaluate(model, loader, criterion, device, task):
    model.eval()
    total_loss = 0.0
    all_preds = []
    all_targets = []

    for images, targets in loader:
        images = images.to(device)
        targets = targets.to(device).squeeze()

        logits = model(images)
        if "multi-label" in task:
            targets_float = targets.float()
            loss = criterion(logits, targets_float)
            preds = torch.sigmoid(logits).detach().cpu().numpy()
        else:
            loss = criterion(logits, targets.long())
            preds = torch.softmax(logits, dim=1).detach().cpu().numpy()

        total_loss += loss.item() * images.size(0)
        all_preds.append(preds)
        all_targets.append(targets.detach().cpu().numpy())

    avg_loss = total_loss / len(loader.dataset)
    y_pred = np.concatenate(all_preds, axis=0)
    y_true = np.concatenate(all_targets, axis=0)

    metrics = compute_metrics(y_true, y_pred, task)
    return avg_loss, metrics


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray, task: str):
    metrics = {}
    if "multi-label" in task:
        y_pred_bin = (y_pred >= 0.5).astype(int)
        metrics["f1_micro"] = f1_score(y_true, y_pred_bin, average="micro")
        # AUC per label if possible
        try:
            metrics["auc_micro"] = roc_auc_score(y_true, y_pred, average="micro")
        except Exception:
            metrics["auc_micro"] = None
    else:
        # multi-class
        y_pred_cls = y_pred.argmax(axis=1)
        metrics["acc"] = accuracy_score(y_true, y_pred_cls)
        # AUC for binary class only
        try:
            if y_pred.shape[1] == 2:
                # use the positive class probability
                metrics["auc"] = roc_auc_score(y_true, y_pred[:, 1])
            else:
                metrics["auc"] = None
        except Exception:
            metrics["auc"] = None
    return metrics


def compute_class_weights(train_dataset, n_classes: int, task: str, device: torch.device) -> Optional[torch.Tensor]:
    # Only apply class weights for single-label classification
    if "multi-label" in task or n_classes <= 1:
        return None

    labels = getattr(train_dataset, "labels", None)
    counts = None
    try:
        if labels is not None:
            y = np.array(labels).squeeze().astype(int)
            counts = np.bincount(y, minlength=n_classes)
        else:
            counts = np.zeros(n_classes, dtype=np.int64)
            for idx in range(len(train_dataset)):
                _, t = train_dataset[idx]
                t = np.array(t).squeeze()
                cls = int(t) if t.ndim == 0 else int(t[0])
                if 0 <= cls < n_classes:
                    counts[cls] += 1
    except Exception:
        counts = None

    if counts is None:
        return None

    # Avoid zero division; ensure all classes have at least count 1
    counts = np.maximum(counts, 1)
    inv_freq = 1.0 / counts.astype(np.float32)
    # Normalize weights to have mean ~1
    inv_freq = inv_freq * (n_classes / inv_freq.sum())

    weights = torch.tensor(inv_freq, dtype=torch.float32, device=device)
    print(f"Computed class weights: {weights.detach().cpu().numpy().tolist()}")
    return weights


def main():
    args = parse_args()
    if args.dataset not in INFO:
        raise ValueError(f"Dataset '{args.dataset}' not found in medmnist.INFO. Available keys include: {list(INFO.keys())[:8]} ...")

    info = INFO[args.dataset]
    # Infer number of classes robustly from INFO
    labels = info.get("label", None)
    if isinstance(labels, dict):
        n_classes = len(labels)
    else:
        n_classes_val = info.get("n_classes", info.get("n_class"))
        if n_classes_val is None:
            n_classes_val = 2 if "binary-class" in info.get("task", "") else 1
        n_classes = int(n_classes_val)
    task = info["task"]

    device = get_device()
    train_loader, val_loader = build_dataloaders(args.dataset, args.batch_size)

    # infer channels from a sample
    sample_img, _ = next(iter(train_loader))
    in_channels = sample_img.shape[1]

    # Prepare class weights for imbalanced datasets
    class_weights = compute_class_weights(train_loader.dataset, n_classes, task, device)

    model = SimpleCNN(in_channels=in_channels, num_classes=n_classes).to(device)
    criterion = select_loss(task, class_weights=class_weights)
    optimizer = optim.Adam(model.parameters(), lr=args.lr)

    # save directory
    run_dir = os.path.join(args.save_dir, args.dataset)
    os.makedirs(run_dir, exist_ok=True)

    best_metric = -np.inf
    best_path = os.path.join(run_dir, "best.pt")
    latest_path = os.path.join(run_dir, "latest.pt")

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        train_loss, train_metrics = train_one_epoch(model, train_loader, criterion, optimizer, device, task)
        val_loss, val_metrics = evaluate(model, val_loader, criterion, device, task)
        dt = time.time() - t0

        # choose a primary metric to track best
        main_metric = None
        if "multi-label" in task:
            main_metric = val_metrics.get("f1_micro", 0.0)
        else:
            # Prefer AUC for binary tasks; fall back to accuracy when AUC unavailable
            if "binary-class" in task and val_metrics.get("auc") is not None:
                main_metric = val_metrics.get("auc", 0.0)
            else:
                main_metric = val_metrics.get("acc", 0.0)

        print(f"Epoch {epoch:02d} | {dt:.1f}s\n"
              f"  Train Loss: {train_loss:.4f} | Train Metrics: {train_metrics}\n"
              f"  Val   Loss: {val_loss:.4f} | Val   Metrics: {val_metrics}")

        # save latest
        torch.save({
            "model_state": model.state_dict(),
            "in_channels": in_channels,
            "n_classes": n_classes,
            "task": task,
            "dataset": args.dataset,
        }, latest_path)

        # save best
        if main_metric > best_metric:
            best_metric = main_metric
            torch.save({
                "model_state": model.state_dict(),
                "in_channels": in_channels,
                "n_classes": n_classes,
                "task": task,
                "dataset": args.dataset,
            }, best_path)
            print(f"  Saved new best checkpoint: {best_path}")

    print(f"Training complete. Latest: {latest_path} | Best: {best_path}")


if __name__ == "__main__":
    main()