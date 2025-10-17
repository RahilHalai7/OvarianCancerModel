import argparse
import os
import torch
import numpy as np
from PIL import Image
from torchvision import transforms
import medmnist
from medmnist import INFO
from models.simple_cnn import SimpleCNN


def parse_args():
    parser = argparse.ArgumentParser(description="Run single-image inference with a trained MedMNIST CNN")
    parser.add_argument("--weights", type=str, required=True, help="Path to model checkpoint (.pt)")
    parser.add_argument("--dataset", type=str, required=True, help="MedMNIST dataset key (used for labels and classes)")
    parser.add_argument("--input", type=str, required=True, help="Path to image file (PNG/JPG)")
    return parser.parse_args()


def load_image(path: str, channels: int):
    img = Image.open(path).convert("L" if channels == 1 else "RGB")
    transform = transforms.Compose([
        transforms.Resize((28, 28)),  # MedMNIST images are typically 28x28; adjust if needed
        transforms.ToTensor()
    ])
    return transform(img).unsqueeze(0)


def main():
    args = parse_args()
    if args.dataset not in INFO:
        raise ValueError(f"Dataset '{args.dataset}' not found in medmnist.INFO.")

    checkpoint = torch.load(args.weights, map_location="cpu")
    in_channels = checkpoint["in_channels"]
    n_classes = checkpoint["n_classes"]
    task = checkpoint["task"]

    model = SimpleCNN(in_channels=in_channels, num_classes=n_classes)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()

    img_tensor = load_image(args.input, channels=in_channels)
    with torch.no_grad():
        logits = model(img_tensor)
        if "multi-label" in task:
            probs = torch.sigmoid(logits).numpy()[0]
            pred = (probs >= 0.5).astype(int)
        else:
            probs = torch.softmax(logits, dim=1).numpy()[0]
            pred_class = int(np.argmax(probs))

    info = INFO[args.dataset]
    labels = info.get("label", None)

    print("Inference Result:")
    if "multi-label" in task:
        print("  Probabilities:", probs)
        print("  Predicted labels (binary):", pred)
    else:
        print("  Probabilities:", probs)
        print("  Predicted class index:", pred_class)
        if labels is not None and 0 <= pred_class < len(labels):
            print("  Predicted class name:", labels[pred_class])


if __name__ == "__main__":
    main()