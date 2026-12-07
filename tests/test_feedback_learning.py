import tempfile
import unittest
import json
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import torch
from PIL import Image

from dataset import grouped_image_split
from feedback_learning import (
    SmallResidualCNN,
    connect_store,
    corrected_coco,
    frozen_split,
    promotion_decision,
    read_all_feedback,
    run_promotion,
    sha256_file,
    unpromoted_feedback,
)


class FeedbackLearningTests(unittest.TestCase):
    def test_operator_correction_updates_only_copy_and_label(self):
        coco = {
            "images": [{"id": 7}],
            "annotations": [
                {"id": 12, "image_id": 7, "category_id": 1, "bbox": [1, 2, 3, 4]},
                {"id": 13, "image_id": 7, "category_id": 2, "bbox": [5, 6, 7, 8]},
            ],
        }
        feedback = [{"id": 1, "annotation_id": 12, "image_id": 7, "category_id": 2}]

        adjusted = corrected_coco(coco, feedback, {7})

        self.assertEqual(adjusted["annotations"][0]["category_id"], 2)
        self.assertEqual(adjusted["annotations"][1]["category_id"], 2)
        self.assertEqual(coco["annotations"][0]["category_id"], 1)

    def test_validation_image_feedback_is_rejected(self):
        coco = {"images": [{"id": 7}], "annotations": [{"id": 12, "image_id": 7}]}
        feedback = [{"id": 1, "annotation_id": 12, "image_id": 7, "category_id": 2}]
        with self.assertRaisesRegex(ValueError, "held-out"):
            corrected_coco(coco, feedback, set())

    def test_latest_operator_correction_wins(self):
        coco = {"images": [{"id": 7}], "annotations": [{"id": 12, "image_id": 7, "category_id": 1}]}
        feedback = [
            {"id": 1, "annotation_id": 12, "image_id": 7, "category_id": 2},
            {"id": 2, "annotation_id": 12, "image_id": 7, "category_id": 1},
        ]
        adjusted = corrected_coco(coco, feedback, {7})
        self.assertEqual(adjusted["annotations"][0]["category_id"], 1)

    def test_candidate_must_not_regress_accuracy(self):
        baseline = {"accuracy": 0.8, "macro_recall": 0.8,
                    "per_class_recall": [0.8, 0.8], "loss": 0.4}
        worse = {"accuracy": 0.79, "macro_recall": 0.8,
                 "per_class_recall": [0.8, 0.8], "loss": 0.3}
        accepted, reason = promotion_decision(baseline, worse)
        self.assertFalse(accepted)
        self.assertIn("accuracy", reason)

    def test_candidate_passing_all_gates_is_accepted(self):
        baseline = {"accuracy": 0.8, "macro_recall": 0.8,
                    "per_class_recall": [0.75, 0.85], "loss": 0.4}
        candidate = {"accuracy": 0.8, "macro_recall": 0.82,
                     "per_class_recall": [0.75, 0.89], "loss": 0.405}
        accepted, _ = promotion_decision(baseline, candidate)
        self.assertTrue(accepted)

    def test_validation_split_is_persisted_and_grouped_by_image(self):
        dataset = SimpleNamespace(
            samples=[{"image_id": image_id, "category_id": 1}
                     for image_id in range(10) for _ in range(2)],
            images={image_id: {} for image_id in range(10)},
        )
        with tempfile.TemporaryDirectory() as temporary:
            registry = Path(temporary)
            train_a, val_a, val_ids_a = frozen_split(dataset, 42, registry)
            train_b, val_b, val_ids_b = frozen_split(dataset, 42, registry)
            self.assertEqual(val_ids_a, val_ids_b)
            self.assertEqual(val_a, val_b)
            self.assertEqual(train_a, train_b)
            self.assertFalse(
                {dataset.samples[index]["image_id"] for index in train_a}
                & {dataset.samples[index]["image_id"] for index in val_a}
            )

    def test_group_split_keeps_rare_class_in_validation_and_training(self):
        samples = []
        for image_id in range(12):
            samples.append({"image_id": image_id, "category_id": 1})
            if image_id < 6:
                samples.append({"image_id": image_id, "category_id": 2})
            if 6 <= image_id < 9:
                samples.append({"image_id": image_id, "category_id": 3})
        dataset = SimpleNamespace(samples=samples, images={i: {} for i in range(12)})

        train, validation, validation_ids = grouped_image_split(dataset, 42)

        train_ids = {samples[index]["image_id"] for index in train}
        self.assertFalse(train_ids & validation_ids)
        for category_id in (1, 2, 3):
            train_class_images = {samples[index]["image_id"] for index in train
                                  if samples[index]["category_id"] == category_id}
            validation_class_images = {samples[index]["image_id"] for index in validation
                                       if samples[index]["category_id"] == category_id}
            self.assertTrue(train_class_images)
            self.assertGreaterEqual(len(validation_class_images),
                                    2 if category_id == 3 else 1)

    def test_sha256_fingerprint(self):
        with tempfile.TemporaryDirectory() as temporary:
            file = Path(temporary) / "sample.bin"
            file.write_bytes(b"reviewed image")
            first = sha256_file(file)
            file.write_bytes(b"changed image")
            self.assertNotEqual(first, sha256_file(file))

    def test_candidate_training_reads_verified_labels_and_preserves_champion_on_rejection(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            images_dir = root / "images"
            images_dir.mkdir()
            images, annotations = [], []
            ann_id = 1
            for image_id in range(1, 25):
                image = Image.new("RGB", (64, 64), (30, 45, 60))
                image.save(images_dir / f"{image_id:02d}.jpg")
                images.append({"id": image_id, "file_name": f"{image_id:02d}.jpg",
                               "width": 64, "height": 64})
                annotations.extend([
                    {"id": ann_id, "image_id": image_id, "category_id": 1,
                     "bbox": [0, 0, 32, 64], "area": 2048, "segmentation": []},
                    {"id": ann_id + 1, "image_id": image_id, "category_id": 2,
                     "bbox": [32, 0, 32, 64], "area": 2048, "segmentation": []},
                ])
                ann_id += 2
            annotations_path = root / "annotations.json"
            annotations_path.write_text(json.dumps({
                "images": images, "annotations": annotations,
                "categories": [{"id": 1, "name": "industrial robotic arm"},
                               {"id": 2, "name": "robotic arm"}],
            }), encoding="utf-8")
            torch.manual_seed(11)
            baseline_path = root / "baseline.pt"
            torch.save({"model": SmallResidualCNN(2).state_dict(),
                        "class_ids": {1: 0, 2: 1}, "seed": 42}, baseline_path)
            registry = root / "registry"
            store_path = root / "feedback.sqlite3"
            connection = connect_store(store_path)
            try:
                from dataset import CocoObjectDataset
                from feedback_learning import stable_split
                dataset = CocoObjectDataset(annotations_path, images_dir)
                train_indices, val_indices, val_ids = stable_split(dataset, 42)
                training_annotation_ids = []
                seen_images = set()
                for index in train_indices:
                    ann = dataset.samples[index]
                    if ann["image_id"] not in seen_images:
                        training_annotation_ids.append(ann)
                        seen_images.add(ann["image_id"])
                    if len(training_annotation_ids) == 6:
                        break
                reviewed = []
                for ann in training_annotation_ids:
                    reviewed.append((ann, "train"))
                for index in val_indices:
                    reviewed.append((dataset.samples[index], "validation"))
                for ann, role in reviewed:
                    path = images_dir / dataset.images[ann["image_id"]]["file_name"]
                    connection.execute(
                        """INSERT INTO feedback
                        (annotation_id,image_id,category_id,predicted_category_id,confidence,
                         bbox_json,image_sha256,reviewer,model_version,split_role,created_at)
                        VALUES (?,?,?,?,?,?,?,?,?,?,?)""",
                        (ann["id"], ann["image_id"], ann["category_id"], ann["category_id"],
                         0.9, json.dumps(ann["bbox"]), sha256_file(path), "test operator", "v000",
                         role, datetime.now(timezone.utc).isoformat()),
                    )
                connection.commit()
            finally:
                connection.close()
            args = SimpleNamespace(
                annotations=str(annotations_path), images=str(images_dir),
                registry=str(registry), checkpoint=str(baseline_path), store=str(store_path),
                seed=42, min_feedback=6, min_images=5, min_validation_feedback=6,
                min_validation_images=4, min_validation_per_class=1, batch_size=16,
                epochs=1, patience=1, learning_rate=1e-4,
            )

            outcome = run_promotion(args)

            manifest = json.loads((registry / "champion.json").read_text(encoding="utf-8"))
            self.assertIn(manifest["version"], {0, 1})
            if outcome:
                self.assertEqual(manifest["version"], 1)
                self.assertTrue((registry / manifest["checkpoint"]).is_file())
            else:
                self.assertEqual(manifest["version"], 0)
                self.assertTrue((registry / "versions" / "model_v000.pt").is_file())


if __name__ == "__main__":
    unittest.main()
