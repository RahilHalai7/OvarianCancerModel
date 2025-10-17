MedMNIST CNN Starter (Windows)

Overview
- Trains a CNN on a MedMNIST dataset and provides an inference script for single-image predictions.
- Default dataset is `breastmnist` (binary cancer classification) as MedMNIST does not include ovarian cancer labels.
- This pipeline is generalizable; you can swap in any MedMNIST dataset or your own ovarian dataset later.

Important Note on Ovarian Cancer
- MedMNIST does not contain an ovarian cancer-labeled dataset. For true ovarian cancer detection, you will need a dataset with ovarian cancer labels (e.g., ultrasound/MRI annotated for ovarian lesions).
- Use this repo to prototype the model and training loop, then adapt the data loader to a custom ovarian dataset when available.

Quickstart
1) Create and activate a virtual environment (optional but recommended):
   - `python -m venv .venv`
   - `./.venv/Scripts/Activate.ps1`
2) Install dependencies:
   - `pip install -r requirements.txt`
3) Train on a MedMNIST dataset (default: breastmnist):
   - `python train.py --dataset breastmnist --epochs 10 --batch-size 64`
4) Run inference on a single image using a saved checkpoint:
   - `python inference.py --weights runs/breastmnist/latest.pt --dataset breastmnist --input path/to/image.png`
5) Evaluate on the test split using a saved checkpoint:
   - `python eval.py --dataset breastmnist --weights runs/breastmnist/latest.pt --batch-size 64`

Datasets
- Supported MedMNIST datasets are defined by `medmnist.INFO`. Examples: `breastmnist`, `pathmnist`, `chestmnist`, `tissuemnist`, etc.
- If your chosen dataset is multi-label (e.g., `chestmnist`), the training loop switches to BCEWithLogitsLoss automatically.

Adapting to Ovarian Cancer
- Replace the MedMNIST loader in `train.py` with a custom `torch.utils.data.Dataset` that returns `(image_tensor, label)` for ovarian cancer.
- Ensure labels are either binary (0/1) or multi-class as needed; the pipeline detects task type and selects the correct loss.

Project Structure
- `requirements.txt` – Python dependencies
- `train.py` – Training loop, metrics, checkpointing
- `inference.py` – Single-image prediction using saved weights
- `eval.py` – Test-set evaluation metrics and loss reporting
- `models/simple_cnn.py` – Lightweight CNN model

Troubleshooting
- If PyTorch installation fails on Windows, ensure you have a compatible Python version (3.9–3.12) and try `pip install torch --index-url https://download.pytorch.org/whl/cpu`.
- If MedMNIST download errors occur, check your internet connection or use a VPN.