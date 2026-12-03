from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Subset
from torch.utils.tensorboard import SummaryWriter
from sklearn.model_selection import GroupShuffleSplit

from dataset import CocoObjectDataset


class ConvBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.layers = nn.Sequential(nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
                                    nn.BatchNorm2d(out_channels), nn.GELU(),
                                    nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
                                    nn.BatchNorm2d(out_channels), nn.GELU())
        self.skip = nn.Conv2d(in_channels, out_channels, 1, bias=False)
        self.pool = nn.MaxPool2d(2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.pool(self.layers(x) + self.skip(x))


class SmallResidualCNN(nn.Module):
    def __init__(self, num_classes: int) -> None:
        super().__init__()
        self.features = nn.Sequential(ConvBlock(3, 32), ConvBlock(32, 64), ConvBlock(64, 128),
                                      nn.AdaptiveAvgPool2d(1), nn.Flatten())
        self.classifier = nn.Sequential(nn.Dropout(0.25), nn.Linear(128, num_classes))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x))


class FocalLoss(nn.Module):
    def __init__(self, gamma: float = 2.0) -> None:
        super().__init__()
        self.gamma = gamma

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        cross_entropy = F.cross_entropy(logits, targets, reduction="none")
        confidence = torch.exp(-cross_entropy)
        return (((1.0 - confidence) ** self.gamma) * cross_entropy).mean()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--annotations", default="data/annotations.json")
    parser.add_argument("--images", default="data/images")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", default="outputs")
    args = parser.parse_args()
    random.seed(args.seed); torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    full = CocoObjectDataset(args.annotations, args.images, augment=False)
    train_full = CocoObjectDataset(args.annotations, args.images, augment=True)
    groups = [sample["image_id"] for sample in full.samples]
    split = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=args.seed)
    train_indices, val_indices = next(split.split(range(len(full)), groups=groups))
    train_set = Subset(train_full, train_indices.tolist())
    val_set = Subset(full, val_indices.tolist())
    sample_indices = train_indices[:8].tolist()
    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_set, batch_size=args.batch_size, shuffle=False, num_workers=0)
    model = SmallResidualCNN(len(full.class_ids)).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", patience=2, factor=0.5)
    criterion = FocalLoss(gamma=2.0)
    output = Path(args.output); output.mkdir(parents=True, exist_ok=True)
    writer = SummaryWriter(str(output / "tensorboard"))
    best, stale, patience = float("inf"), 0, 4
    history = []
    for epoch in range(args.epochs):
        model.train(); total_loss = total_correct = count = 0
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = criterion(logits, labels)
            loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); optimizer.step()
            total_loss += loss.item() * labels.size(0)
            total_correct += (logits.argmax(1) == labels).sum().item(); count += labels.size(0)
        train_loss, train_acc = total_loss / count, total_correct / count
        model.eval(); val_sum = val_correct = val_count = 0
        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(device), labels.to(device)
                logits = model(images); loss = criterion(logits, labels)
                val_sum += loss.item() * labels.size(0)
                val_correct += (logits.argmax(1) == labels).sum().item(); val_count += labels.size(0)
        val_loss, val_acc = val_sum / val_count, val_correct / val_count
        scheduler.step(val_loss)
        record = {"epoch": epoch+1, "train_loss": train_loss, "train_accuracy": train_acc,
                  "val_loss": val_loss, "val_accuracy": val_acc, "lr": optimizer.param_groups[0]["lr"]}
        history.append(record); print(json.dumps(record))
        for key, value in record.items():
            if key != "epoch": writer.add_scalar(key, value, epoch+1)
        sample_images = torch.stack([train_full[index][0] for index in sample_indices])
        writer.add_images("augmented_training_samples", sample_images.cpu(), epoch+1)
        if val_loss < best:
            best, stale = val_loss, 0
            torch.save({"model": model.state_dict(), "class_ids": full.class_ids, "seed": args.seed}, output / "best_model.pt")
        else:
            stale += 1
            if stale >= patience:
                print(f"Early stopping after epoch {epoch+1}"); break
    (output / "metrics.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    writer.close()
    print(f"Saved best checkpoint and metrics under {output.resolve()}; device={device}")


if __name__ == "__main__":
    main()
