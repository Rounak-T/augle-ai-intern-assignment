import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from fastapi.testclient import TestClient
from PIL import Image

import api
from train import SmallResidualCNN


class ApiWorkflowTests(unittest.TestCase):
    def test_upload_inspect_correct_and_retrieve_cited_procedure(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            image_dir = root / "images"
            training_dir = root / "training"
            registry = training_dir / "model_registry"
            image_dir.mkdir(parents=True)
            training_dir.mkdir(parents=True)
            images, annotations = [], []
            for index in range(5):
                filename = f"image_{index}.jpg"
                Image.new("RGB", (128, 128), (30 + index * 5, 60, 90)).save(image_dir / filename)
                images.append({"id": index + 1, "file_name": filename,
                               "width": 128, "height": 128,
                               "source_page": "test fixture", "license_name": "test"})
                annotations.append({"id": index + 1, "image_id": index + 1,
                                    "category_id": 1 + index % 2,
                                    "bbox": [12, 10, 90, 100], "area": 9000,
                                    "iscrowd": 0, "segmentation": []})
            coco_path = root / "annotations.json"
            coco_path.write_text(json.dumps({
                "images": images, "annotations": annotations,
                "categories": [{"id": 1, "name": "industrial robotic arm"},
                               {"id": 2, "name": "robotic arm"}],
            }), encoding="utf-8")
            (training_dir / "metrics.json").write_text(json.dumps([
                {"epoch": 1, "train_loss": 0.2, "val_accuracy": 0.75},
            ]), encoding="utf-8")
            checkpoint = training_dir / "best_model.pt"
            torch.manual_seed(4)
            model = SmallResidualCNN(2)
            torch.save({"model": model.state_dict(), "class_ids": {1: 0, 2: 1}, "seed": 42}, checkpoint)
            history_db = root / "history.sqlite3"
            feedback_db = training_dir / "feedback.sqlite3"
            supplemental = registry / "operator_feedback_coco.json"
            registry.mkdir(parents=True)
            api.MODEL_CACHE.update(version=None, model=None, class_ids=None)
            with patch.multiple(
                api, ANNOTATIONS=coco_path, IMAGE_DIR=image_dir, TRAINING_DIR=training_dir,
                CHECKPOINT=checkpoint, REGISTRY=registry, FEEDBACK_DB=feedback_db,
                HISTORY_DB=history_db, SUPPLEMENTAL_COCO=supplemental,
            ):
                with TestClient(api.app) as client:
                    self.assertEqual(client.get("/api/health").status_code, 200)
                    gallery = client.get("/api/images?limit=5").json()
                    self.assertEqual(gallery["total"], 5)
                    self.assertEqual(client.get("/").status_code, 200)
                    self.assertEqual(client.get("/static/styles.css").status_code, 200)
                    self.assertEqual(client.get("/static/app.js").status_code, 200)
                    self.assertEqual(client.get("/api/images/1/file").status_code, 200)
                    procedures = client.get("/api/procedures").json()["items"]
                    self.assertTrue(any("operator-review.md" in item["source"]
                                        for item in procedures))

                    form = {"image_id": "1", "annotation_id": "1", "workcell": "CELL-TEST"}
                    inspected = client.post("/api/inspections", data=form)
                    self.assertEqual(inspected.status_code, 200, inspected.text)
                    result = inspected.json()
                    self.assertIn(result["status"], {"CLASSIFIED", "REVIEW"})
                    self.assertIn("image_sha256", result)
                    history = client.get(f"/api/inspections/{result['id']}").json()
                    self.assertEqual(history["events"][0]["actor"], "model")

                    feedback = client.post(
                        f"/api/inspections/{result['id']}/feedback",
                        json={"category_id": 2, "reviewer": "test-operator", "note": "verified"},
                    )
                    self.assertEqual(feedback.status_code, 200, feedback.text)
                    updated = client.get(f"/api/inspections/{result['id']}").json()
                    self.assertEqual(updated["feedback_category_id"], 2)
                    self.assertEqual(updated["status"], "FEEDBACK_RECORDED")

                    upload_image = Image.new("RGB", (128, 128), (40, 90, 120))
                    from io import BytesIO
                    buffer = BytesIO()
                    upload_image.save(buffer, format="PNG")
                    uploaded = client.post(
                        "/api/inspections",
                        data={"bbox": json.dumps([8, 9, 100, 105]), "workcell": "CELL-TEST"},
                        files={"file": ("operator.png", buffer.getvalue(), "image/png")},
                    )
                    self.assertEqual(uploaded.status_code, 200, uploaded.text)
                    uploaded_result = uploaded.json()
                    self.assertEqual(uploaded_result["source"], "uploaded")
                    corrected = client.post(
                        f"/api/inspections/{uploaded_result['id']}/feedback",
                        json={"category_id": 1, "reviewer": "test-operator"},
                    )
                    self.assertEqual(corrected.status_code, 200, corrected.text)
                    supplemental_data = json.loads(supplemental.read_text(encoding="utf-8"))
                    self.assertEqual(len(supplemental_data["images"]), 1)
                    self.assertTrue(supplemental_data["annotations"][0]["reviewed_by_operator"])

                    answer = client.post("/api/assistant/query", json={
                        "question": "What should an operator check before reviewing a crop?",
                        "use_llm": False,
                    })
                    self.assertEqual(answer.status_code, 200, answer.text)
                    self.assertTrue(any("operator-review.md" in source["source"]
                                        for source in answer.json()["evidence"]))
                    metrics_answer = client.post("/api/assistant/query", json={
                        "question": "What were the training metrics for epoch 1?",
                        "use_llm": False,
                    })
                    self.assertEqual(metrics_answer.status_code, 200, metrics_answer.text)
                    self.assertTrue(any("Training metrics" in source["source"]
                                        for source in metrics_answer.json()["evidence"]))

                    model_status = client.get("/api/model").json()
                    self.assertEqual(model_status["reviewed_examples"], 2)
                    self.assertEqual(client.get("/api/inspections").json()["items"][0]["id"],
                                     uploaded_result["id"])

                    fake_detector = lambda _im, candidate_labels=None, threshold=0.1: [
                        {
                            "label": candidate_labels[0],
                            "score": 0.42,
                            "box": {"xmin": 10.0, "ymin": 12.0, "xmax": 110.0, "ymax": 116.0},
                        }
                    ]
                    with patch.object(api, "get_owlvit_detector", return_value=fake_detector):
                        detected = client.post(
                            "/api/detections",
                            files={"file": ("operator.png", buffer.getvalue(), "image/png")},
                        )
                        self.assertEqual(detected.status_code, 200, detected.text)
                        det_body = detected.json()
                        self.assertEqual(len(det_body["detections"]), 1)
                        self.assertEqual(det_body["detections"][0]["category"], "industrial robotic arm")
                        self.assertEqual(det_body["detections"][0]["bbox"], [10.0, 12.0, 100.0, 104.0])

                        auto_inspected = client.post(
                            "/api/inspections",
                            data={"workcell": "CELL-TEST"},
                            files={"file": ("operator.png", buffer.getvalue(), "image/png")},
                        )
                        self.assertEqual(auto_inspected.status_code, 200, auto_inspected.text)
                        self.assertEqual(auto_inspected.json()["bbox"], [10.0, 12.0, 100.0, 104.0])
            api.MODEL_CACHE.update(version=None, model=None, class_ids=None)


if __name__ == "__main__":
    unittest.main()
