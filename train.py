"""
Script Training & Evaluasi Model CNN Klasifikasi Penyakit Daun Jagung (5 Kelas).

Contoh penggunaan:
  1. Mode cepat (uji coba di CPU, 200 gambar/kelas, 5 epoch):
     python train.py --max-per-class 200 --epochs 5

  2. Mode penuh (seluruh 12.395 gambar, MobileNetV2 Transfer Learning):
     python train.py --arch mobilenet_v2 --epochs 15 --batch-size 32

  3. Mode Custom CNN dari awal (scratch):
     python train.py --arch custom_cnn --epochs 20 --batch-size 32
"""

import argparse
import json
import os
import random
import time
from pathlib import Path
from typing import List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
import torch.nn as nn
from PIL import Image, ImageOps
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from tqdm import tqdm

from model import build_model

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
EXCLUDED_DIRS = {"corn_leaf_cnn", "models", "outputs", "__pycache__", ".git", ".venv", "venv"}
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def seed_everything(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def discover_dataset(
    data_dir: Path, max_per_class: int = 0, seed: int = 42
) -> Tuple[List[Path], List[int], List[str]]:
    """Memindai subfolder kelas yang berisi file gambar."""
    if not data_dir.exists():
        raise FileNotFoundError(f"Folder dataset tidak ditemukan: {data_dir}")

    class_dirs = sorted(
        [
            d
            for d in data_dir.iterdir()
            if d.is_dir() and d.name not in EXCLUDED_DIRS and not d.name.startswith(".")
        ],
        key=lambda p: p.name.lower(),
    )

    class_names: List[str] = []
    image_paths: List[Path] = []
    labels: List[int] = []
    rng = random.Random(seed)

    for folder in class_dirs:
        files = [
            f for f in folder.rglob("*") if f.is_file() and f.suffix.lower() in IMAGE_EXTENSIONS
        ]
        if not files:
            continue

        class_idx = len(class_names)
        class_names.append(folder.name)

        if max_per_class > 0 and len(files) > max_per_class:
            rng.shuffle(files)
            files = files[:max_per_class]

        image_paths.extend(files)
        labels.extend([class_idx] * len(files))

    if len(class_names) < 2:
        raise ValueError(
            f"Minimal diperlukan 2 folder kelas gambar di {data_dir}, ditemukan: {class_names}"
        )

    return image_paths, labels, class_names


class CornLeafDataset(Dataset):
    """Dataset PyTorch dengan handling EXIF orientation & gambar corrupt."""

    def __init__(self, paths: List[Path], labels: List[int], transform=None):
        self.paths = paths
        self.labels = labels
        self.transform = transform

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int):
        img_path = self.paths[idx]
        label = self.labels[idx]
        try:
            with Image.open(img_path) as img:
                img = ImageOps.exif_transpose(img).convert("RGB")
        except Exception:
            # Fallback jika ada 1-2 file rusak agar training tidak crash
            img = Image.new("RGB", (224, 224), color=(0, 0, 0))

        if self.transform:
            img = self.transform(img)
        return img, label


def get_transforms(img_size: int = 224):
    train_tf = transforms.Compose(
        [
            transforms.Resize((img_size, img_size)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomVerticalFlip(p=0.2),
            transforms.RandomRotation(degrees=20),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.05),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )
    eval_tf = transforms.Compose(
        [
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )
    return train_tf, eval_tf


def compute_class_weights(labels: List[int], num_classes: int) -> torch.Tensor:
    counts = np.bincount(labels, minlength=num_classes).astype(np.float32)
    counts = np.maximum(counts, 1.0)
    weights = counts.sum() / (num_classes * counts)
    return torch.tensor(weights, dtype=torch.float32)


def train_one_epoch(model, loader, criterion, optimizer, device, epoch: int, total_epochs: int):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    pbar = tqdm(loader, desc=f"Epoch {epoch}/{total_epochs} [Train]", leave=False)
    for images, targets in pbar:
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, targets)
        loss.backward()
        optimizer.step()

        batch_size = targets.size(0)
        running_loss += loss.item() * batch_size
        preds = outputs.argmax(dim=1)
        correct += (preds == targets).sum().item()
        total += batch_size
        pbar.set_postfix(loss=f"{running_loss / total:.4f}", acc=f"{correct / total:.4f}")

    return running_loss / total, correct / total


@torch.no_grad()
def evaluate(model, loader, criterion, device, desc: str = "Val"):
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0
    all_preds: List[int] = []
    all_targets: List[int] = []

    pbar = tqdm(loader, desc=f"[{desc}]", leave=False)
    for images, targets in pbar:
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        outputs = model(images)
        loss = criterion(outputs, targets)

        batch_size = targets.size(0)
        running_loss += loss.item() * batch_size
        preds = outputs.argmax(dim=1)
        correct += (preds == targets).sum().item()
        total += batch_size

        all_preds.extend(preds.cpu().tolist())
        all_targets.extend(targets.cpu().tolist())

    return running_loss / total, correct / total, all_targets, all_preds


def save_training_plots(history: dict, out_path: Path) -> None:
    epochs = range(1, len(history["train_loss"]) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    axes[0].plot(epochs, history["train_acc"], "o-", label="Train Acc")
    axes[0].plot(epochs, history["val_acc"], "s-", label="Val Acc")
    axes[0].set_title("Akurasi Training vs Validasi")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Accuracy")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(epochs, history["train_loss"], "o-", label="Train Loss")
    axes[1].plot(epochs, history["val_loss"], "s-", label="Val Loss")
    axes[1].set_title("Loss Training vs Validasi")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Loss")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


def save_confusion_matrix(y_true, y_pred, class_names: List[str], out_path: Path) -> None:
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(8, 6.5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Greens",
        xticklabels=class_names,
        yticklabels=class_names,
        ax=ax,
    )
    ax.set_xlabel("Prediksi Model")
    ax.set_ylabel("Label Sebenarnya")
    ax.set_title("Confusion Matrix - Data Uji Daun Jagung")
    plt.xticks(rotation=30, ha="right")
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


def parse_args():
    project_dir = Path(__file__).resolve().parent
    default_data_dir = project_dir.parent

    parser = argparse.ArgumentParser(
        description="Training Model CNN Klasifikasi Penyakit Daun Jagung"
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=default_data_dir,
        help="Folder utama yang berisi subfolder kelas daun jagung",
    )
    parser.add_argument(
        "--arch",
        type=str,
        default="mobilenet_v2",
        choices=["mobilenet_v2", "custom_cnn"],
        help="Arsitektur CNN: mobilenet_v2 (transfer learning) atau custom_cnn (dari awal)",
    )
    parser.add_argument("--epochs", type=int, default=12, help="Jumlah epoch training")
    parser.add_argument("--batch-size", type=int, default=32, help="Ukuran batch")
    parser.add_argument("--img-size", type=int, default=224, help="Resolusi input citra (px)")
    parser.add_argument("--lr", type=float, default=1e-3, help="Learning rate awal")
    parser.add_argument(
        "--unfreeze-epoch",
        type=int,
        default=5,
        help="Epoch untuk fine-tuning backbone MobileNetV2 (0 = tidak unfreeze)",
    )
    parser.add_argument(
        "--max-per-class",
        type=int,
        default=0,
        help="Batasi jumlah gambar per kelas (0 = gunakan semua gambar)",
    )
    parser.add_argument(
        "--no-pretrained",
        action="store_true",
        help="Jangan unduh bobot pretrained ImageNet (untuk offline/scratch)",
    )
    parser.add_argument("--num-workers", type=int, default=0, help="Jumlah worker DataLoader")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    return parser.parse_args()


def main():
    args = parse_args()
    seed_everything(args.seed)

    project_dir = Path(__file__).resolve().parent
    models_dir = project_dir / "models"
    outputs_dir = project_dir / "outputs"
    models_dir.mkdir(parents=True, exist_ok=True)
    outputs_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("=" * 60)
    print("TRAINING CNN KLASIFIKASI PENYAKIT DAUN JAGUNG")
    print("=" * 60)
    print(f"Device       : {device}")
    print(f"Dataset Dir  : {args.data_dir}")
    print(f"Arsitektur   : {args.arch}")
    print(f"Image Size   : {args.img_size}x{args.img_size}")
    print(f"Epochs       : {args.epochs} | Batch Size: {args.batch_size} | LR: {args.lr}")

    # 1. Load & split dataset (70% Train, 15% Val, 15% Test)
    paths, labels, class_names = discover_dataset(
        args.data_dir, max_per_class=args.max_per_class, seed=args.seed
    )
    print(f"\nKelas ditemukan ({len(class_names)}): {class_names}")
    counts = np.bincount(labels, minlength=len(class_names))
    for name, c in zip(class_names, counts):
        print(f"  - {name:20s}: {c} gambar")
    print(f"Total gambar digunakan : {len(paths)}")

    x_train, x_temp, y_train, y_temp = train_test_split(
        paths, labels, test_size=0.30, stratify=labels, random_state=args.seed
    )
    x_val, x_test, y_val, y_test = train_test_split(
        x_temp, y_temp, test_size=0.50, stratify=y_temp, random_state=args.seed
    )
    print(f"Split -> Train: {len(x_train)} | Val: {len(x_val)} | Test: {len(x_test)}\n")

    train_tf, eval_tf = get_transforms(args.img_size)
    train_ds = CornLeafDataset(x_train, y_train, transform=train_tf)
    val_ds = CornLeafDataset(x_val, y_val, transform=eval_tf)
    test_ds = CornLeafDataset(x_test, y_test, transform=eval_tf)

    pin_memory = device.type == "cuda"
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=pin_memory,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=pin_memory,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=pin_memory,
    )

    # 2. Build model
    use_pretrained = not args.no_pretrained
    model = build_model(
        arch=args.arch,
        num_classes=len(class_names),
        pretrained=use_pretrained,
        freeze_backbone=(args.arch == "mobilenet_v2" and use_pretrained),
    ).to(device)

    class_weights = compute_class_weights(y_train, len(class_names)).to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()), lr=args.lr, weight_decay=1e-4
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=2
    )

    # 3. Training Loop
    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}
    best_val_acc = 0.0
    model_path = models_dir / "corn_leaf_cnn.pth"
    start_time = time.time()

    for epoch in range(1, args.epochs + 1):
        # Fine-tuning bertahap untuk MobileNetV2
        if (
            args.arch == "mobilenet_v2"
            and use_pretrained
            and args.unfreeze_epoch > 0
            and epoch == args.unfreeze_epoch
        ):
            print(f"\n[Fine-Tuning] Membuka 4 blok terakhir MobileNetV2 pada epoch {epoch}...")
            for param in model.features[-4:].parameters():
                param.requires_grad = True
            optimizer = torch.optim.AdamW(
                filter(lambda p: p.requires_grad, model.parameters()),
                lr=args.lr * 0.2,
                weight_decay=1e-4,
            )
            scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
                optimizer, mode="max", factor=0.5, patience=2
            )

        t0 = time.time()
        train_loss, train_acc = train_one_epoch(
            model, train_loader, criterion, optimizer, device, epoch, args.epochs
        )
        val_loss, val_acc, _, _ = evaluate(model, val_loader, criterion, device, desc="Val")
        scheduler.step(val_acc)

        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)

        elapsed = time.time() - t0
        marker = ""
        if val_acc >= best_val_acc:
            best_val_acc = val_acc
            checkpoint = {
                "arch": args.arch,
                "img_size": args.img_size,
                "class_names": class_names,
                "model_state_dict": model.state_dict(),
                "best_val_acc": best_val_acc,
            }
            torch.save(checkpoint, model_path)
            marker = "  <-- BEST SAVED"

        print(
            f"Epoch {epoch:02d}/{args.epochs:02d} ({elapsed:5.1f}s) | "
            f"Train Loss: {train_loss:.4f} Acc: {train_acc*100:5.2f}% | "
            f"Val Loss: {val_loss:.4f} Acc: {val_acc*100:5.2f}%{marker}"
        )

    total_time = time.time() - start_time
    print(f"\nTraining selesai dalam {total_time/60:.2f} menit. Best Val Acc: {best_val_acc*100:.2f}%")

    # 4. Evaluasi akhir pada Test Set menggunakan model terbaik
    best_ckpt = torch.load(model_path, map_location=device, weights_only=True)
    model.load_state_dict(best_ckpt["model_state_dict"])
    test_loss, test_acc, y_true, y_pred = evaluate(model, test_loader, criterion, device, desc="Test")

    report = classification_report(y_true, y_pred, target_names=class_names, digits=4, zero_division=0)
    print("\n" + "=" * 60)
    print(f"HASIL EVALUASI TEST SET -> Loss: {test_loss:.4f} | Accuracy: {test_acc*100:.2f}%")
    print("=" * 60)
    print(report)

    # Simpan artefak evaluasi
    (models_dir / "class_names.json").write_text(
        json.dumps(class_names, indent=2), encoding="utf-8"
    )
    (outputs_dir / "classification_report.txt").write_text(report, encoding="utf-8")
    save_training_plots(history, outputs_dir / "training_history.png")
    save_confusion_matrix(y_true, y_pred, class_names, outputs_dir / "confusion_matrix.png")

    metrics = {
        "arch": args.arch,
        "img_size": args.img_size,
        "epochs": args.epochs,
        "total_images": len(paths),
        "best_val_acc": round(best_val_acc, 4),
        "test_acc": round(test_acc, 4),
        "test_loss": round(test_loss, 4),
        "class_names": class_names,
        "training_seconds": round(total_time, 1),
    }
    (outputs_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    print(f"Model tersimpan di     : {model_path}")
    print(f"Grafik & laporan di    : {outputs_dir}")


if __name__ == "__main__":
    main()
