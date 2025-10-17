import argparse
import os
from typing import Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import transforms
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

import medmnist
from medmnist import INFO

from models.simple_cnn import SimpleCNN


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate a trained CNN on MedMNIST test split")
    parser.add_argument("--dataset", type=str, default="breastmnist", help="MedMNIST dataset key (e.g., breastmnist, pathmnist, chestmnist)")
    parser.add_argument("--batch-size", type=int, default=64, help="Batch size for evaluation")
    parser.add_argument("--weights", type=str, default=None, help="Path to checkpoint (.pt). Defaults to runs/<dataset>/latest.pt")
    return parser.parse_args()


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def build_test_loader(dataflag: str, batch_size: int) -> Tuple[DataLoader, dict]:
    info = INFO[dataflag]
    DataClass = getattr(medmnist, info["python_class"])  # e.g., medmnist.BreastMNIST

    transform = transforms.Compose([
        transforms.ToTensor()  # match train.py to avoid channel normalization mismatches
    ])

    test_ds = DataClass(split="test", transform=transform, download=True)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=0)
    return test_loader, info


def select_loss(task: str) -> nn.Module:
    # task examples: 'multi-class', 'multi-label, binary-class'
    if "multi-label" in task:
        return nn.BCEWithLogitsLoss()
    return nn.CrossEntropyLoss()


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
        try:
            metrics["auc_micro"] = roc_auc_score(y_true, y_pred, average="micro")
        except Exception:
            metrics["auc_micro"] = None
    else:
        y_pred_cls = y_pred.argmax(axis=1)
        metrics["acc"] = accuracy_score(y_true, y_pred_cls)
        try:
            if y_pred.shape[1] == 2:
                metrics["auc"] = roc_auc_score(y_true, y_pred[:, 1])
            else:
                metrics["auc"] = None
        except Exception:
            metrics["auc"] = None
    return metrics


def main():
    args = parse_args()
    dataset = args.dataset
    weights_path = args.weights or os.path.join("runs", dataset, "latest.pt")

    if dataset not in INFO:
        raise ValueError(f"Dataset '{dataset}' not found in medmnist.INFO. Available keys include: {list(INFO.keys())[:8]} ...")

    device = get_device()
    test_loader, info = build_test_loader(dataset, args.batch_size)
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

    # infer channels from a sample (fallback if checkpoint doesn't store it)
    sample_img, _ = next(iter(test_loader))
    in_channels_from_data = sample_img.shape[1]

    # load checkpoint (should match what train.py saves)
    if not os.path.isfile(weights_path):
        raise FileNotFoundError(f"Checkpoint not found: {weights_path}")

    ckpt = torch.load(weights_path, map_location=device)
    in_channels = ckpt.get("in_channels", in_channels_from_data)
    n_classes_ckpt = ckpt.get("n_classes", n_classes)
    task_ckpt = ckpt.get("task", task)
    dataset_ckpt = ckpt.get("dataset", dataset)

    if dataset_ckpt != dataset:
        print(f"Warning: checkpoint was trained on '{dataset_ckpt}' but you requested '{dataset}'.")

    model = SimpleCNN(in_channels=in_channels, num_classes=n_classes_ckpt).to(device)
    model.load_state_dict(ckpt["model_state"])

    criterion = select_loss(task_ckpt)

    test_loss, test_metrics = evaluate(model, test_loader, criterion, device, task_ckpt)
    print(f"Test Loss: {test_loss:.4f} | Test Metrics: {test_metrics}")


if __name__ == "__main__":
    main()