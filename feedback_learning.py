from __future__ import annotations

"""Human-reviewed feedback and guarded fine-tuning for the crop classifier.

Reviewed labels are staged in SQLite. A candidate starts from the current
champion, is fine-tuned on the corrected training split, and is promoted only
when it passes checks against a frozen image-level holdout set.
"""

import argparse
import hashlib
import json
import os
import random
import shutil
import sqlite3
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Subset, WeightedRandomSampler

from dataset import CocoObjectDataset, grouped_image_split
from train import FocalLoss, SmallResidualCNN


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def connect_store(path: str | Path) -> sqlite3.Connection:
    store = Path(path)
    store.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(store)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA journal_mode=WAL")
    connection.execute("PRAGMA foreign_keys=ON")
    connection.execute(
        """CREATE TABLE IF NOT EXISTS feedback (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            annotation_id INTEGER NOT NULL,
            image_id INTEGER NOT NULL,
            category_id INTEGER NOT NULL,
            predicted_category_id INTEGER NOT NULL,
            confidence REAL NOT NULL,
            bbox_json TEXT NOT NULL,
            image_sha256 TEXT NOT NULL,
            reviewer TEXT NOT NULL,
            model_version TEXT NOT NULL,
            split_role TEXT NOT NULL DEFAULT 'train',
            created_at TEXT NOT NULL
        )"""
    )
    columns = {row[1] for row in connection.execute("PRAGMA table_info(feedback)")}
    if "split_role" not in columns:
        connection.execute("ALTER TABLE feedback ADD COLUMN split_role TEXT NOT NULL DEFAULT 'train'")
    connection.execute(
        """CREATE TABLE IF NOT EXISTS promotion_runs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            version INTEGER,
            status TEXT NOT NULL,
            checkpoint TEXT,
            feedback_ids_json TEXT NOT NULL,
            baseline_metrics_json TEXT,
            candidate_metrics_json TEXT,
            note TEXT NOT NULL,
            created_at TEXT NOT NULL
        )"""
    )
    connection.commit()
    return connection


def load_json(path: str | Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def load_training_coco(annotation_file: str | Path, registry: str | Path) -> dict[str, Any]:
    """Merge operator-uploaded, human-labelled examples without editing source COCO."""
    coco = load_json(annotation_file)
    supplemental_path = Path(registry) / "operator_feedback_coco.json"
    if not supplemental_path.exists():
        return coco
    supplemental = load_json(supplemental_path)
    if supplemental.get("categories") != coco.get("categories"):
        raise ValueError("Supplemental feedback categories do not match the base COCO categories")
    known_images = {int(item["id"]) for item in coco.get("images", [])}
    known_annotations = {int(item["id"]) for item in coco.get("annotations", [])}
    if known_images & {int(item["id"]) for item in supplemental.get("images", [])}:
        raise ValueError("Supplemental COCO reuses a base image ID")
    if known_annotations & {int(item["id"]) for item in supplemental.get("annotations", [])}:
        raise ValueError("Supplemental COCO reuses a base annotation ID")
    coco["images"].extend(supplemental.get("images", []))
    coco["annotations"].extend(supplemental.get("annotations", []))
    return coco


def stable_split(dataset: CocoObjectDataset, seed: int) -> tuple[list[int], list[int], set[int]]:
    """Reproduce the training split and return train/validation IDs by image."""
    train_indices, validation_indices, validation_ids = grouped_image_split(dataset, seed)
    train_ids = {int(dataset.samples[index]["image_id"]) for index in train_indices}
    if train_ids & validation_ids:
        raise RuntimeError("Image-level split leaked an image across train and validation")
    return train_indices, validation_indices, validation_ids


def frozen_split(
    dataset: CocoObjectDataset, seed: int, registry: Path,
) -> tuple[list[int], list[int], set[int]]:
    """Persist the initial image-level holdout so future dataset additions cannot move it."""
    _, _, proposed_validation_ids = stable_split(dataset, seed)
    path = registry / "validation_image_ids.json"
    if path.exists():
        validation_ids = {int(value) for value in load_json(path)["image_ids"]}
        available_ids = {int(image_id) for image_id in dataset.images}
        missing = validation_ids - available_ids
        if missing:
            raise ValueError(
                "Frozen validation images are missing from the current COCO file: "
                + ", ".join(map(str, sorted(missing)[:10]))
            )
    else:
        validation_ids = proposed_validation_ids
        atomic_json(path, {"seed": seed, "image_ids": sorted(validation_ids)})
    groups = [int(sample["image_id"]) for sample in dataset.samples]
    validation_indices = [index for index, image_id in enumerate(groups)
                          if image_id in validation_ids]
    train_indices = [index for index, image_id in enumerate(groups)
                     if image_id not in validation_ids]
    if not validation_indices or not train_indices:
        raise ValueError("Frozen image-level split must contain training and validation samples")
    return train_indices, validation_indices, validation_ids


def corrected_coco(
    coco: dict[str, Any],
    feedback: list[sqlite3.Row | dict[str, Any]],
    train_image_ids: set[int],
) -> dict[str, Any]:
    """Apply the latest operator label per annotation without mutating the input."""
    result = json.loads(json.dumps(coco))
    annotations = {item["id"]: item for item in result["annotations"]}
    valid_categories = {int(item["id"]) for item in result.get("categories", [])}
    latest: dict[int, sqlite3.Row | dict[str, Any]] = {}
    for row in feedback:
        annotation_id = int(row["annotation_id"])
        current = latest.get(annotation_id)
        if current is None or int(row["id"]) > int(current["id"]):
            latest[annotation_id] = row
    for annotation_id, row in latest.items():
        annotation = annotations.get(annotation_id)
        if annotation is None:
            raise ValueError(f"Reviewed annotation {annotation_id} is missing from the COCO file")
        if int(annotation["image_id"]) != int(row["image_id"]):
            raise ValueError(f"Reviewed annotation {annotation_id} now points to a different image")
        if int(annotation["image_id"]) not in train_image_ids:
            raise ValueError("Feedback from the held-out validation images cannot be used for training")
        try:
            category_id = int(row["category_id"])
        except (KeyError, IndexError, TypeError) as exc:
            raise ValueError("Feedback record has no corrected category_id") from exc
        if valid_categories and category_id not in valid_categories:
            raise ValueError(f"Reviewed category {category_id} is missing from the COCO categories")
        saved_bbox = row.get("bbox_json") if isinstance(row, dict) else row["bbox_json"]
        if saved_bbox:
            saved_bbox = json.loads(saved_bbox) if isinstance(saved_bbox, str) else saved_bbox
            original_bbox = annotation.get("bbox", [])
            if len(saved_bbox) != len(original_bbox) or any(
                abs(float(left) - float(right)) > 1e-4
                for left, right in zip(saved_bbox, original_bbox)
            ):
                raise ValueError(f"Reviewed annotation {annotation_id} has changed geometry")
        annotation["category_id"] = category_id
    return result


def classification_metrics(
    model: torch.nn.Module,
    loader: DataLoader,
    num_classes: int,
    device: torch.device,
) -> dict[str, Any]:
    model.eval()
    confusion = np.zeros((num_classes, num_classes), dtype=np.int64)
    total_loss = 0.0
    total = 0
    criterion = FocalLoss(gamma=2.0)
    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            logits = model(images)
            loss = criterion(logits, labels)
            predictions = logits.argmax(dim=1)
            total_loss += float(loss.item()) * int(labels.size(0))
            total += int(labels.size(0))
            for actual, predicted in zip(labels.cpu().tolist(), predictions.cpu().tolist()):
                confusion[int(actual), int(predicted)] += 1
    if total == 0:
        raise ValueError("Validation split is empty")
    supports = confusion.sum(axis=1)
    recalls = [
        float(confusion[index, index] / supports[index]) if supports[index] else 0.0
        for index in range(num_classes)
    ]
    return {
        "loss": total_loss / total,
        "accuracy": float(np.trace(confusion) / total),
        "macro_recall": float(np.mean(recalls)),
        "per_class_recall": recalls,
        "count": total,
    }


def promotion_decision(
    baseline: dict[str, Any], candidate: dict[str, Any],
    max_accuracy_drop: float = 0.0, max_loss_increase: float = 0.01,
    max_class_recall_drop: float = 0.05,
) -> tuple[bool, str]:
    """Conservative same-holdout gate; defaults reject any accuracy regression."""
    if candidate["accuracy"] < baseline["accuracy"] - max_accuracy_drop:
        return False, "candidate validation accuracy regressed"
    if candidate["macro_recall"] < baseline["macro_recall"] - max_class_recall_drop:
        return False, "candidate macro recall regressed beyond the allowed margin"
    if candidate["loss"] > baseline["loss"] + max_loss_increase:
        return False, "candidate validation loss regressed beyond the allowed margin"
    for index, baseline_recall in enumerate(baseline["per_class_recall"]):
        if candidate["per_class_recall"][index] < baseline_recall - max_class_recall_drop:
            return False, f"candidate recall regressed for class index {index}"
    return True, "candidate passed the validation promotion gate"


def atomic_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(temporary, path)


def init_registry(registry: Path, initial_checkpoint: Path, seed: int) -> dict[str, Any]:
    registry.mkdir(parents=True, exist_ok=True)
    manifest_path = registry / "champion.json"
    if manifest_path.exists():
        return load_json(manifest_path)
    if not initial_checkpoint.is_file():
        raise FileNotFoundError(f"Initial model checkpoint not found: {initial_checkpoint}")
    versions = registry / "versions"
    versions.mkdir(parents=True, exist_ok=True)
    baseline_path = versions / "model_v000.pt"
    shutil.copy2(initial_checkpoint, baseline_path)
    manifest = {
        "version": 0,
        "checkpoint": os.path.relpath(baseline_path.resolve(), registry.resolve()),
        "seed": seed,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "sha256": sha256_file(baseline_path),
        "source": "initial training checkpoint",
    }
    atomic_json(manifest_path, manifest)
    return manifest


def resolve_champion(registry: Path, initial_checkpoint: Path, seed: int) -> tuple[dict[str, Any], Path]:
    manifest = init_registry(registry, initial_checkpoint, seed)
    checkpoint = (registry / manifest["checkpoint"]).resolve()
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Champion checkpoint not found: {checkpoint}")
    expected = manifest.get("sha256")
    if expected and sha256_file(checkpoint) != expected:
        raise RuntimeError("Champion checkpoint integrity check failed")
    return manifest, checkpoint


def read_all_feedback(connection: sqlite3.Connection) -> list[sqlite3.Row]:
    return list(connection.execute("SELECT * FROM feedback ORDER BY id"))


def unpromoted_feedback(connection: sqlite3.Connection) -> list[sqlite3.Row]:
    promoted: set[int] = set()
    for row in connection.execute("SELECT feedback_ids_json FROM promotion_runs WHERE status='promoted'"):
        promoted.update(json.loads(row["feedback_ids_json"]))
    return [row for row in read_all_feedback(connection) if row["id"] not in promoted]


def record_run(
    connection: sqlite3.Connection, status: str, feedback_ids: list[int], note: str,
    version: int | None = None, checkpoint: str | None = None,
    baseline: dict[str, Any] | None = None, candidate: dict[str, Any] | None = None,
) -> None:
    connection.execute(
        """INSERT INTO promotion_runs
        (version,status,checkpoint,feedback_ids_json,baseline_metrics_json,
         candidate_metrics_json,note,created_at) VALUES (?,?,?,?,?,?,?,?)""",
        (version, status, checkpoint, json.dumps(feedback_ids),
         json.dumps(baseline) if baseline is not None else None,
         json.dumps(candidate) if candidate is not None else None,
         note, datetime.now(timezone.utc).isoformat()),
    )
    connection.commit()


def run_promotion(args: argparse.Namespace, force: bool = False) -> bool:
    annotation_path = Path(args.annotations)
    image_dir = Path(args.images)
    registry = Path(args.registry)
    initial_checkpoint = Path(args.checkpoint)
    store = connect_store(args.store)
    try:
        coco = load_training_coco(annotation_path, registry)
        base_dataset = CocoObjectDataset(annotation_path, image_dir, augment=False, coco_data=coco)
        checkpoint_payload = torch.load(initial_checkpoint, map_location="cpu", weights_only=False)
        seed = int(checkpoint_payload.get("seed", 42))
        manifest, champion_path = resolve_champion(registry, initial_checkpoint, seed)
        train_indices, validation_indices, validation_ids = frozen_split(base_dataset, seed, registry)
        pending = unpromoted_feedback(store)
        all_feedback = read_all_feedback(store)
        pending_train = [row for row in pending if row["split_role"] != "validation"]
        pending_train_annotations = {int(row["annotation_id"]) for row in pending_train}
        pending_train_images = {int(row["image_id"]) for row in pending_train}
        validation_feedback = [row for row in all_feedback if row["split_role"] == "validation"]
        latest_validation = {int(row["annotation_id"]): row for row in validation_feedback}
        validation_classes = {int(row["category_id"]) for row in latest_validation.values()}
        validation_counts: dict[int, int] = {}
        for row in latest_validation.values():
            category_id = int(row["category_id"])
            validation_counts[category_id] = validation_counts.get(category_id, 0) + 1
        validation_image_count = len({int(row["image_id"]) for row in latest_validation.values()})
        if not force and (
            len(pending_train_annotations) < args.min_feedback
            or len(pending_train_images) < args.min_images
            or len(latest_validation) < args.min_validation_feedback
            or validation_image_count < args.min_validation_images
            or not set(base_dataset.categories) <= validation_classes
            or any(validation_counts.get(category_id, 0) < args.min_validation_per_class
                   for category_id in base_dataset.categories)
        ):
            print(
                f"Waiting for reviewed examples: train={len(pending_train_annotations)}/{args.min_feedback} "
                f"annotations across {len(pending_train_images)}/{args.min_images} images; "
                f"human-verified holdout={len(latest_validation)}/{args.min_validation_feedback} "
                f"annotations across {validation_image_count}/{args.min_validation_images} images "
                f"({len(validation_classes)}/{len(base_dataset.categories)} classes; "
                f"minimum {args.min_validation_per_class} per class)."
            )
            return False
        train_feedback = [row for row in all_feedback if row["split_role"] != "validation"]
        for row in train_feedback + list(latest_validation.values()):
            image_meta = base_dataset.images.get(int(row["image_id"]))
            if image_meta is None:
                raise ValueError(f"Feedback {row['id']} references an image missing from COCO")
            image_path = image_dir / image_meta["file_name"]
            if sha256_file(image_path) != row["image_sha256"]:
                raise RuntimeError(
                    f"Image changed after operator review ({image_meta['file_name']}); "
                    "review it again before training."
                )
        train_image_ids = {base_dataset.samples[index]["image_id"] for index in train_indices}
        adjusted = corrected_coco(coco, train_feedback, train_image_ids)
        validation_coco = corrected_coco(coco, list(latest_validation.values()), validation_ids)
        verified_validation_ids = set(latest_validation)
        validation_indices = [
            index for index in validation_indices
            if int(base_dataset.samples[index]["id"]) in verified_validation_ids
        ]
        # The candidate and champion are measured only against operator-verified holdout crops.
        corrected_dataset = CocoObjectDataset(
            annotation_path, image_dir, augment=True, coco_data=adjusted
        )
        validation_dataset = CocoObjectDataset(
            annotation_path, image_dir, augment=False, coco_data=validation_coco
        )
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        batch_size = args.batch_size
        corrected_annotation_ids = {int(row["annotation_id"]) for row in train_feedback}
        sample_weights = [
            2.5 if int(base_dataset.samples[index]["id"]) in corrected_annotation_ids else 1.0
            for index in train_indices
        ]
        train_loader = DataLoader(
            Subset(corrected_dataset, train_indices), batch_size=batch_size,
            sampler=WeightedRandomSampler(
                sample_weights, num_samples=len(sample_weights), replacement=True,
            ), num_workers=0,
        )
        validation_loader = DataLoader(
            Subset(validation_dataset, validation_indices), batch_size=batch_size,
            shuffle=False, num_workers=0,
        )
        classes = len(base_dataset.class_ids)
        baseline_payload = torch.load(champion_path, map_location=device, weights_only=False)
        if baseline_payload.get("class_ids") != base_dataset.class_ids:
            raise ValueError("Current model classes do not match the COCO categories")
        baseline_model = SmallResidualCNN(classes).to(device)
        baseline_model.load_state_dict(baseline_payload["model"])
        baseline_metrics = classification_metrics(
            baseline_model, validation_loader, classes, device
        )

        random.seed(args.seed)
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)
        candidate_model = SmallResidualCNN(classes).to(device)
        candidate_model.load_state_dict(baseline_payload["model"])
        optimizer = torch.optim.AdamW(candidate_model.parameters(), lr=args.learning_rate,
                                      weight_decay=1e-4)
        criterion = FocalLoss(gamma=2.0)
        best_state = None
        best_loss = float("inf")
        stale = 0
        for epoch in range(args.epochs):
            candidate_model.train()
            total_loss = 0.0
            total_count = 0
            for images, labels in train_loader:
                images, labels = images.to(device), labels.to(device)
                optimizer.zero_grad(set_to_none=True)
                loss = criterion(candidate_model(images), labels)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(candidate_model.parameters(), 1.0)
                optimizer.step()
                total_loss += float(loss.item()) * int(labels.size(0))
                total_count += int(labels.size(0))
            metrics = classification_metrics(candidate_model, validation_loader, classes, device)
            print(json.dumps({"epoch": epoch + 1, "train_loss": total_loss / max(total_count, 1),
                              "validation": metrics}))
            if metrics["loss"] < best_loss:
                best_loss = metrics["loss"]
                best_state = {key: value.detach().cpu().clone()
                              for key, value in candidate_model.state_dict().items()}
                stale = 0
            else:
                stale += 1
                if stale >= args.patience:
                    print(f"Early stopping candidate training after epoch {epoch + 1}")
                    break
        if best_state is None:
            raise RuntimeError("Candidate training did not produce a checkpoint")
        candidate_model.load_state_dict(best_state)
        candidate_metrics = classification_metrics(
            candidate_model, validation_loader, classes, device
        )
        accepted, reason = promotion_decision(baseline_metrics, candidate_metrics)
        pending_ids = [int(row["id"]) for row in pending]
        existing_versions = [
            int(path.stem.rsplit("v", 1)[1])
            for path in (registry / "versions").glob("model_v*.pt")
            if path.stem.rsplit("v", 1)[-1].isdigit()
        ]
        next_version = max(existing_versions, default=int(manifest["version"])) + 1
        if not accepted:
            record_run(store, "rejected", pending_ids, reason, next_version,
                       baseline=baseline_metrics, candidate=candidate_metrics)
            print(f"Candidate rejected: {reason}. Current model remains v{manifest['version']:03d}.")
            return False

        versions_dir = registry / "versions"
        versions_dir.mkdir(parents=True, exist_ok=True)
        final_path = versions_dir / f"model_v{next_version:03d}.pt"
        staging_path = versions_dir / f".model_v{next_version:03d}.staging.pt"
        torch.save({
            "model": best_state,
            "class_ids": base_dataset.class_ids,
            "seed": seed,
            "version": next_version,
            "parent_version": int(manifest["version"]),
            "trained_feedback_ids": pending_ids,
            "validation_metrics": candidate_metrics,
            "created_at": datetime.now(timezone.utc).isoformat(),
        }, staging_path)
        os.replace(staging_path, final_path)
        new_manifest = {
            "version": next_version,
            "parent_version": int(manifest["version"]),
            "checkpoint": os.path.relpath(final_path.resolve(), registry.resolve()),
            "seed": seed,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "sha256": sha256_file(final_path),
            "validation_metrics": candidate_metrics,
            "feedback_ids": pending_ids,
        }
        atomic_json(registry / "champion.json", new_manifest)
        record_run(store, "promoted", pending_ids, reason, next_version,
                   str(final_path), baseline_metrics, candidate_metrics)
        print(f"Promoted model v{next_version:03d}; future predictions will load it as champion.")
        print(f"Champion checkpoint: {final_path}")
        return True
    finally:
        store.close()


def preview_crop(image_path: Path, bbox: list[float]) -> None:
    with Image.open(image_path) as image:
        x, y, width, height = bbox
        bounds = (max(0, int(x)), max(0, int(y)),
                  min(image.width, int(x + width)), min(image.height, int(y + height)))
        image.crop(bounds).show(title="Operator review crop")


def review(args: argparse.Namespace) -> None:
    annotation_path, image_dir = Path(args.annotations), Path(args.images)
    coco = load_training_coco(annotation_path, args.registry)
    dataset = CocoObjectDataset(annotation_path, image_dir, augment=False, coco_data=coco)
    payload = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    seed = int(payload.get("seed", 42))
    manifest, checkpoint_path = resolve_champion(Path(args.registry), Path(args.checkpoint), seed)
    train_indices, validation_indices, validation_ids = frozen_split(
        dataset, seed, Path(args.registry)
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = SmallResidualCNN(len(dataset.class_ids)).to(device)
    champion_payload = torch.load(checkpoint_path, map_location=device, weights_only=False)
    if champion_payload.get("class_ids") != dataset.class_ids:
        raise ValueError("Current model classes do not match the COCO categories")
    model.load_state_dict(champion_payload["model"])
    model.eval()
    categories = {int(item["id"]): item["name"] for item in coco["categories"]}
    connection = connect_store(args.store)
    try:
        reviewed = {int(row["annotation_id"]) for row in read_all_feedback(connection)}
        candidates = [index for index in train_indices + validation_indices
                      if dataset.samples[index]["id"] not in reviewed]
        scored: list[tuple[float, int, int, int, str]] = []
        with torch.no_grad():
            for index in candidates:
                tensor, _ = dataset[index]
                logits = model(tensor.unsqueeze(0).to(device))
                probabilities = torch.softmax(logits, dim=1)[0]
                confidence, class_index = probabilities.max(dim=0)
                category_id = next(
                    category_id for category_id, idx in dataset.class_ids.items()
                    if idx == int(class_index)
                )
                role = "validation" if int(dataset.samples[index]["image_id"]) in validation_ids else "train"
                scored.append((float(confidence), index, category_id,
                               int(dataset.samples[index]["id"]), role))
        scored.sort(key=lambda item: item[0])
        if not scored:
            print("No unreviewed training annotations remain in the training split.")
            return
        print("Review queue sorted from lowest model confidence to highest.")
        print("Validation-split crops are collected as evaluation labels only; they never enter training.")
        print("Enter a category ID after checking the crop, S to skip, or Q to finish.\n")
        accepted = 0
        for confidence, index, predicted_id, annotation_id, role in scored[:args.limit]:
            ann = dataset.samples[index]
            meta = dataset.images[ann["image_id"]]
            image_path = image_dir / meta["file_name"]
            split_label = "VALIDATION HOLDOUT" if role == "validation" else "TRAINING SAMPLE"
            print(f"Annotation {annotation_id} | {split_label} | {meta['file_name']} | "
                  f"model: {categories[predicted_id]} ({confidence:.1%}) | "
                  f"current COCO label: {categories[int(ann['category_id'])]}")
            if not args.no_preview:
                preview_crop(image_path, ann["bbox"])
            answer = input("Correct category ID [" + ", ".join(map(str, sorted(categories))) + "] / S / Q: ").strip()
            if answer.lower() in {"q", "quit"}:
                break
            if answer.lower() in {"s", "skip", ""}:
                continue
            try:
                corrected_id = int(answer)
            except ValueError:
                print("Invalid category ID; skipped.")
                continue
            if corrected_id not in categories:
                print("That category ID is not in this dataset; skipped.")
                continue
            connection.execute(
                """INSERT INTO feedback
                (annotation_id,image_id,category_id,predicted_category_id,confidence,
                 bbox_json,image_sha256,reviewer,model_version,split_role,created_at)
                VALUES (?,?,?,?,?,?,?,?,?,?,?)""",
                (annotation_id, int(ann["image_id"]), corrected_id, predicted_id,
                 confidence, json.dumps(ann["bbox"]), sha256_file(image_path),
                 args.reviewer, f"v{int(manifest['version']):03d}",
                 "validation" if int(ann["image_id"]) in validation_ids else "train",
                 datetime.now(timezone.utc).isoformat()),
            )
            connection.commit()
            accepted += 1
            print(f"Saved reviewed label: {categories[corrected_id]}\n")
        print(f"Saved {accepted} operator-reviewed examples.")
    finally:
        connection.close()
    if not args.no_auto_train:
        run_promotion(args)


def status(args: argparse.Namespace) -> None:
    manifest, checkpoint = resolve_champion(Path(args.registry), Path(args.checkpoint), 42)
    connection = connect_store(args.store)
    try:
        total = connection.execute("SELECT COUNT(*) FROM feedback").fetchone()[0]
        pending = unpromoted_feedback(connection)
    finally:
        connection.close()
    print(f"Champion model: v{int(manifest['version']):03d} ({checkpoint})")
    print(f"Reviewed records: {total}; unpromoted records: {len(pending)}")


def rollback(args: argparse.Namespace) -> None:
    registry = Path(args.registry)
    connection = connect_store(args.store)
    try:
        manifest, _ = resolve_champion(registry, Path(args.checkpoint), 42)
        current_version = int(manifest["version"])
        available: dict[int, Path] = {}
        for path in (registry / "versions").glob("model_v*.pt"):
            suffix = path.stem.rsplit("v", 1)[-1]
            if suffix.isdigit():
                available[int(suffix)] = path
        target = args.to_version
        if target is None:
            previous = [version for version in available if version < current_version]
            if not previous:
                raise ValueError("No earlier model version is available to roll back to")
            target = max(previous)
        if target not in available:
            raise ValueError(f"Model version v{target:03d} is not in the local registry")
        target_path = available[target]
        payload = torch.load(target_path, map_location="cpu", weights_only=False)
        new_manifest = {
            "version": target,
            "checkpoint": os.path.relpath(target_path.resolve(), registry.resolve()),
            "seed": int(payload.get("seed", 42)),
            "created_at": datetime.now(timezone.utc).isoformat(),
            "sha256": sha256_file(target_path),
            "validation_metrics": payload.get("validation_metrics"),
            "rollback_from_version": current_version,
        }
        atomic_json(registry / "champion.json", new_manifest)
        record_run(connection, "rollback", [],
                   f"active champion changed from v{current_version:03d} to v{target:03d}",
                   target, str(target_path))
        print(f"Rolled active champion back to v{target:03d}; retained all versioned checkpoints.")
    finally:
        connection.close()


def predict(args: argparse.Namespace) -> None:
    initial_checkpoint, registry = Path(args.checkpoint), Path(args.registry)
    payload = torch.load(initial_checkpoint, map_location="cpu", weights_only=False)
    manifest, champion_path = resolve_champion(registry, initial_checkpoint,
                                               int(payload.get("seed", 42)))
    checkpoint = torch.load(champion_path, map_location="cpu", weights_only=False)
    category_names = load_json(args.annotations)["categories"]
    categories = {int(item["id"]): item["name"] for item in category_names}
    model = SmallResidualCNN(len(checkpoint["class_ids"]))
    model.load_state_dict(checkpoint["model"])
    model.eval()
    with Image.open(args.image) as source:
        if args.bbox:
            x, y, width, height = args.bbox
            image = source.crop((int(x), int(y), int(x + width), int(y + height)))
        else:
            raise ValueError("Provide --bbox x y width height; the model classifies an object crop")
        rgb = np.asarray(image.convert("RGB"))
    import cv2
    crop = cv2.resize(rgb, (128, 128), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
    crop = (crop - 0.5) / 0.5
    tensor = torch.from_numpy(crop.transpose(2, 0, 1).copy()).unsqueeze(0)
    with torch.no_grad():
        probabilities = torch.softmax(model(tensor), dim=1)[0]
    index = int(probabilities.argmax())
    category_id = next(category_id for category_id, class_index in checkpoint["class_ids"].items()
                       if class_index == index)
    print(json.dumps({"model_version": int(manifest["version"]),
                      "prediction": categories[int(category_id)],
                      "confidence": float(probabilities[index])}, indent=2))


def make_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Review model predictions and safely update the champion CNN")
    parser.add_argument("--annotations", default="outputs/highres_data/annotations.json")
    parser.add_argument("--images", default="outputs/highres_images")
    parser.add_argument("--checkpoint", default="outputs/highres_training/best_model.pt")
    parser.add_argument("--registry", default="outputs/highres_training/model_registry")
    parser.add_argument("--store", default="outputs/highres_training/review_feedback.sqlite3")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--min-feedback", type=int, default=12,
                        help="distinct newly reviewed annotations required before training")
    parser.add_argument("--min-images", type=int, default=8,
                        help="distinct source images required before training")
    parser.add_argument("--min-validation-feedback", type=int, default=12,
                        help="human-verified holdout crops required for model comparison")
    parser.add_argument("--min-validation-images", type=int, default=6,
                        help="distinct images represented in the verified holdout")
    parser.add_argument("--min-validation-per-class", type=int, default=2,
                        help="verified holdout examples required for each class")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--patience", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    subparsers = parser.add_subparsers(dest="command", required=True)
    review_parser = subparsers.add_parser("review", help="inspect low-confidence crops and save corrections")
    review_parser.add_argument("--limit", type=int, default=25)
    review_parser.add_argument("--reviewer", default=os.environ.get("USER") or os.environ.get("USERNAME") or "operator")
    review_parser.add_argument("--no-preview", action="store_true",
                               help="do not open crop images in the system image viewer")
    review_parser.add_argument("--no-auto-train", action="store_true",
                               help="store feedback without triggering candidate training")
    subparsers.add_parser("promote", help="attempt a guarded candidate-model update")
    subparsers.add_parser("status", help="show current model and queued feedback")
    rollback_parser = subparsers.add_parser("rollback", help="activate the previous version or a chosen version")
    rollback_parser.add_argument("--to-version", type=int)
    predict_parser = subparsers.add_parser("predict", help="classify an image crop with the current champion")
    predict_parser.add_argument("--image", required=True)
    predict_parser.add_argument("--bbox", type=float, nargs=4, metavar=("X", "Y", "W", "H"), required=True)
    return parser


def main() -> None:
    parser = make_parser()
    args = parser.parse_args()
    try:
        if args.command == "review":
            review(args)
        elif args.command == "promote":
            run_promotion(args)
        elif args.command == "status":
            status(args)
        elif args.command == "rollback":
            rollback(args)
        elif args.command == "predict":
            predict(args)
    except (FileNotFoundError, ValueError, RuntimeError, sqlite3.Error) as exc:
        print(f"Feedback workflow error: {exc}", file=sys.stderr)
        raise SystemExit(2) from exc


if __name__ == "__main__":
    main()
