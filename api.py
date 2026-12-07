from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sqlite3
import threading
import uuid
from datetime import datetime, timezone
from io import BytesIO
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from fastapi import BackgroundTasks, FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel, Field

from collect_and_annotate import detect_image_objects
from dataset import CocoObjectDataset
from feedback_learning import (
    SmallResidualCNN,
    connect_store,
    frozen_split,
    load_json,
    load_training_coco,
    read_all_feedback,
    resolve_champion,
    run_promotion,
    sha256_file,
    unpromoted_feedback,
)


ROOT = Path(__file__).resolve().parent
OUTPUTS = ROOT / "outputs"
ANNOTATIONS = Path(os.environ.get("AUGLE_ANNOTATIONS", OUTPUTS / "highres_data" / "annotations.json"))
IMAGE_DIR = Path(os.environ.get("AUGLE_IMAGE_DIR", OUTPUTS / "highres_images"))
TRAINING_DIR = Path(os.environ.get("AUGLE_TRAINING_DIR", OUTPUTS / "highres_training_guarded"))
CHECKPOINT = Path(os.environ.get("AUGLE_CHECKPOINT", TRAINING_DIR / "best_model.pt"))
REGISTRY = Path(os.environ.get("AUGLE_REGISTRY", TRAINING_DIR / "model_registry"))
FEEDBACK_DB = Path(os.environ.get("AUGLE_FEEDBACK_DB", TRAINING_DIR / "review_feedback.sqlite3"))
HISTORY_DB = Path(os.environ.get("AUGLE_HISTORY_DB", OUTPUTS / "inspection_history.sqlite3"))
SUPPLEMENTAL_COCO = REGISTRY / "operator_feedback_coco.json"
WEB_DIR = ROOT / "web"
MAX_UPLOAD_BYTES = 15 * 1024 * 1024
REVIEW_THRESHOLD = float(os.environ.get("REVIEW_CONFIDENCE_THRESHOLD", "0.72"))
TRAINING_LOCK = threading.Lock()
DETECTOR_LOCK = threading.Lock()
HISTORY_INIT_LOCK = threading.Lock()
_INITIALIZED_HISTORY_DBS: set[Path] = set()
DETECTOR_CACHE: dict[str, Any] = {"detector": None}
MODEL_CACHE: dict[str, Any] = {"version": None, "model": None, "class_ids": None}
TRAINING_STATE: dict[str, Any] = {"status": "idle", "message": "No candidate training is running."}

app = FastAPI(title="Augle Workcell Intelligence", version="1.0.0")
app.mount("/static", StaticFiles(directory=WEB_DIR), name="static")


class FeedbackRequest(BaseModel):
    category_id: int = Field(ge=1)
    reviewer: str = Field(default="operator", min_length=1, max_length=64)
    note: str = Field(default="", max_length=1000)


class AssistantRequest(BaseModel):
    question: str = Field(min_length=1, max_length=1000)
    use_llm: bool = False


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def history_connection() -> sqlite3.Connection:
    HISTORY_DB.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(HISTORY_DB, timeout=30)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA busy_timeout=30000")
    db_key = HISTORY_DB.resolve()
    if db_key not in _INITIALIZED_HISTORY_DBS:
        with HISTORY_INIT_LOCK:
            if db_key not in _INITIALIZED_HISTORY_DBS:
                connection.execute("PRAGMA journal_mode=WAL")
                connection.executescript(
                    """CREATE TABLE IF NOT EXISTS inspections (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        image_id INTEGER,
                        annotation_id INTEGER,
                        dataset_image_id INTEGER,
                        dataset_annotation_id INTEGER,
                        file_name TEXT NOT NULL,
                        source TEXT NOT NULL,
                        source_page TEXT NOT NULL DEFAULT '',
                        license_name TEXT NOT NULL DEFAULT '',
                        bbox_json TEXT NOT NULL,
                        predicted_category_id INTEGER NOT NULL,
                        predicted_category TEXT NOT NULL,
                        confidence REAL NOT NULL,
                        status TEXT NOT NULL,
                        model_version INTEGER NOT NULL,
                        image_sha256 TEXT NOT NULL,
                        workcell TEXT NOT NULL,
                        created_at TEXT NOT NULL,
                        feedback_category_id INTEGER,
                        reviewer TEXT,
                        feedback_note TEXT
                    );
                    CREATE TABLE IF NOT EXISTS inspection_events (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        inspection_id INTEGER NOT NULL,
                        status TEXT NOT NULL,
                        actor TEXT NOT NULL,
                        details_json TEXT NOT NULL,
                        created_at TEXT NOT NULL,
                        FOREIGN KEY(inspection_id) REFERENCES inspections(id)
                    );
                    CREATE TABLE IF NOT EXISTS training_jobs (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        status TEXT NOT NULL,
                        message TEXT NOT NULL,
                        created_at TEXT NOT NULL,
                        updated_at TEXT NOT NULL
                    );"""
                )
                inspection_columns = {row[1] for row in connection.execute("PRAGMA table_info(inspections)")}
                for column in ("source_page", "license_name"):
                    if column not in inspection_columns:
                        connection.execute(f"ALTER TABLE inspections ADD COLUMN {column} TEXT NOT NULL DEFAULT ''")
                _INITIALIZED_HISTORY_DBS.add(db_key)
    return connection


def get_coco() -> dict[str, Any]:
    if not ANNOTATIONS.is_file():
        raise HTTPException(
            status_code=503,
            detail="High-resolution dataset is not available. Generate it with the collection command in README.md.",
        )
    return load_training_coco(ANNOTATIONS, REGISTRY)


def current_model() -> tuple[torch.nn.Module, dict[int, int], int]:
    if not CHECKPOINT.is_file():
        raise HTTPException(status_code=503, detail="Trained checkpoint not found; train the model before inspecting.")
    try:
        manifest, checkpoint_path = resolve_champion(REGISTRY, CHECKPOINT, 42)
        version = int(manifest["version"])
        coco = get_coco()
        seed = int(manifest.get("seed", 42))
        frozen_split(CocoObjectDataset(ANNOTATIONS, IMAGE_DIR, augment=False, coco_data=coco),
                     seed, REGISTRY)
        if MODEL_CACHE["version"] != version or MODEL_CACHE["model"] is None:
            payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
            model = SmallResidualCNN(len(payload["class_ids"]))
            model.load_state_dict(payload["model"])
            model.eval()
            MODEL_CACHE.update(version=version, model=model, class_ids=payload["class_ids"])
        return MODEL_CACHE["model"], MODEL_CACHE["class_ids"], version
    except (FileNotFoundError, RuntimeError, KeyError, ValueError) as exc:
        raise HTTPException(status_code=503, detail=f"Model registry is not ready: {exc}") from exc


def crop_tensor(image: Image.Image, bbox: list[float]) -> torch.Tensor:
    x, y, width, height = bbox
    left, top = max(0, int(x)), max(0, int(y))
    right, bottom = min(image.width, int(x + width)), min(image.height, int(y + height))
    if right <= left or bottom <= top:
        raise ValueError("The selected box is outside the image or has zero area")
    rgb = np.asarray(image.convert("RGB").crop((left, top, right, bottom)))
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    resized = cv2.resize(bgr, (128, 128), interpolation=cv2.INTER_AREA)
    rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    normalized = (rgb - 0.5) / 0.5
    return torch.from_numpy(normalized.transpose(2, 0, 1).copy()).unsqueeze(0)


def classify(image: Image.Image, bbox: list[float], categories: dict[int, str]) -> dict[str, Any]:
    model, class_ids, version = current_model()
    tensor = crop_tensor(image, bbox)
    with torch.no_grad():
        probabilities = torch.softmax(model(tensor), dim=1)[0]
    class_index = int(probabilities.argmax())
    category_id = next(int(key) for key, index in class_ids.items() if int(index) == class_index)
    return {
        "category_id": category_id,
        "category": categories.get(category_id, "unknown"),
        "confidence": float(probabilities[class_index]),
        "model_version": version,
    }


def insert_event(connection: sqlite3.Connection, inspection_id: int, status: str,
                 actor: str, details: dict[str, Any]) -> None:
    connection.execute(
        "INSERT INTO inspection_events (inspection_id,status,actor,details_json,created_at) VALUES (?,?,?,?,?)",
        (inspection_id, status, actor, json.dumps(details), utc_now()),
    )


def decode_uploaded_image(upload: UploadFile) -> Image.Image:
    contents = upload.file.read(MAX_UPLOAD_BYTES + 1)
    if len(contents) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Image exceeds the 15 MB upload limit")
    try:
        with Image.open(BytesIO(contents)) as opened:
            opened.verify()
        with Image.open(BytesIO(contents)) as opened:
            if opened.width * opened.height > 30_000_000:
                raise HTTPException(status_code=413, detail="Image dimensions exceed the 30-megapixel limit")
            return opened.convert("RGB")
    except (UnidentifiedImageError, OSError) as exc:
        raise HTTPException(status_code=415, detail="Upload must be a valid image file") from exc


def encode_image(upload: UploadFile) -> tuple[Image.Image, str, str]:
    image = decode_uploaded_image(upload)
    image_id = uuid.uuid4().hex
    relative = Path("operator_uploads") / f"{image_id}.jpg"
    absolute = IMAGE_DIR / relative
    absolute.parent.mkdir(parents=True, exist_ok=True)
    image.save(absolute, format="JPEG", quality=94, optimize=True)
    return image, relative.as_posix(), sha256_file(absolute)


def get_owlvit_detector():
    if os.environ.get("AUGLE_DISABLE_OWLVIT") == "1":
        raise RuntimeError("OWL-ViT auto-detection is disabled by configuration")
    with DETECTOR_LOCK:
        if DETECTOR_CACHE["detector"] is None:
            from transformers import pipeline
            DETECTOR_CACHE["detector"] = pipeline(
                "zero-shot-object-detection",
                model="google/owlvit-base-patch32",
            )
        return DETECTOR_CACHE["detector"]


def detect_uploaded_objects(
    image: Image.Image,
    categories: list[dict[str, Any]],
    threshold: float = 0.10,
) -> tuple[list[dict[str, Any]], str | None]:
    labels = [str(item["name"]) for item in categories]
    label_to_id = {str(item["name"]): int(item["id"]) for item in categories}
    try:
        detector = get_owlvit_detector()
        raw = detect_image_objects(image, labels, threshold=threshold, detector=detector)
    except Exception as exc:
        return [], f"OWL-ViT detection unavailable ({type(exc).__name__}); draw a crop manually."
    detections = [
        {
            "id": index,
            "category_id": label_to_id.get(item["label"]),
            "category": item["label"],
            "bbox": [round(float(value), 2) for value in item["bbox"]],
            "score": round(float(item["score"]), 4),
        }
        for index, item in enumerate(raw[:8], 1)
    ]
    return detections, None


def append_supplemental_example(
    *, inspection: sqlite3.Row, category_id: int,
) -> tuple[int, int]:
    coco = get_coco()
    existing_images = {int(image["id"]) for image in coco["images"]}
    existing_annotations = {int(annotation["id"]) for annotation in coco["annotations"]}
    image_id = (max(existing_images) + 1) if existing_images else 1
    annotation_id = (max(existing_annotations) + 1) if existing_annotations else 1
    if SUPPLEMENTAL_COCO.exists():
        supplemental = load_json(SUPPLEMENTAL_COCO)
    else:
        supplemental = {"images": [], "annotations": [], "categories": coco["categories"]}
    image_path = IMAGE_DIR / inspection["file_name"]
    with Image.open(image_path) as image:
        width, height = image.size
    bbox = json.loads(inspection["bbox_json"])
    supplemental["images"].append({
        "id": image_id,
        "file_name": inspection["file_name"],
        "width": width,
        "height": height,
        "source_page": "operator-uploaded review sample",
        "license_url": "",
        "author": inspection["reviewer"] or "operator",
        "credit": "Operator supplied; local demonstration data",
        "license": 0,
        "license_name": "operator-provided",
    })
    supplemental["annotations"].append({
        "id": annotation_id,
        "image_id": image_id,
        "category_id": category_id,
        "bbox": bbox,
        "area": float(bbox[2]) * float(bbox[3]),
        "iscrowd": 0,
        "score": float(inspection["confidence"]),
        "segmentation": [],
        "reviewed_by_operator": True,
    })
    from feedback_learning import atomic_json
    atomic_json(SUPPLEMENTAL_COCO, supplemental)
    return image_id, annotation_id


def feedback_state() -> dict[str, Any]:
    store = connect_store(FEEDBACK_DB)
    try:
        all_rows = read_all_feedback(store)
        pending = unpromoted_feedback(store)
        train_pending = [row for row in pending if row["split_role"] != "validation"]
        validation_rows = [row for row in all_rows if row["split_role"] == "validation"]
        latest_validation = {int(row["annotation_id"]): row for row in validation_rows}
        validation_counts: dict[int, int] = {}
        for row in latest_validation.values():
            category_id = int(row["category_id"])
            validation_counts[category_id] = validation_counts.get(category_id, 0) + 1
        return {
            "pending_annotations": len({int(row["annotation_id"]) for row in train_pending}),
            "pending_images": len({int(row["image_id"]) for row in train_pending}),
            "reviewed_examples": len(all_rows),
            "verified_holdout_annotations": len(latest_validation),
            "verified_holdout_images": len({int(row["image_id"]) for row in latest_validation.values()}),
            "verified_holdout_classes": sorted({int(row["category_id"])
                                                 for row in latest_validation.values()}),
            "verified_holdout_class_counts": validation_counts,
        }
    finally:
        store.close()


def update_training_job(status: str, message: str) -> None:
    TRAINING_STATE.update(status=status, message=message, updated_at=utc_now())
    connection = history_connection()
    try:
        connection.execute(
            "INSERT INTO training_jobs (status,message,created_at,updated_at) VALUES (?,?,?,?)",
            (status, message, utc_now(), utc_now()),
        )
        connection.commit()
    finally:
        connection.close()


def train_candidate_job() -> None:
    try:
        update_training_job("training", "Fine-tuning a candidate and checking the frozen holdout.")
        args = argparse.Namespace(
            annotations=str(ANNOTATIONS), images=str(IMAGE_DIR), checkpoint=str(CHECKPOINT),
            registry=str(REGISTRY), store=str(FEEDBACK_DB), seed=42, min_feedback=12,
            min_images=8, min_validation_feedback=12, min_validation_images=6,
            min_validation_per_class=2, batch_size=16, epochs=5,
            patience=2, learning_rate=1e-4,
        )
        promoted = run_promotion(args)
        MODEL_CACHE.update(version=None, model=None, class_ids=None)
        update_training_job(
            "promoted" if promoted else "rejected",
            "Candidate passed validation and is now active." if promoted
            else "Candidate did not pass the promotion gate; the previous model remains active.",
        )
    except Exception as exc:
        update_training_job("failed", f"Candidate training failed: {type(exc).__name__}: {exc}")
    finally:
        TRAINING_LOCK.release()


def schedule_candidate_if_ready(background_tasks: BackgroundTasks) -> dict[str, Any]:
    state = feedback_state()
    coco = get_coco()
    categories = {int(item["id"]) for item in coco["categories"]}
    class_counts = state["verified_holdout_class_counts"]
    ready = (state["pending_annotations"] >= 12 and state["pending_images"] >= 8
             and state["verified_holdout_annotations"] >= 12
             and state["verified_holdout_images"] >= 6
             and categories <= set(state["verified_holdout_classes"])
             and all(class_counts.get(category_id, 0) >= 2 for category_id in categories))
    scheduled = False
    if ready and TRAINING_LOCK.acquire(blocking=False):
        update_training_job("queued", "Enough training feedback and verified holdout data collected; candidate training is queued.")
        background_tasks.add_task(train_candidate_job)
        scheduled = True
    return {"scheduled": scheduled, **state,
            "threshold": {"annotations": 12, "images": 8,
                          "verified_holdout_annotations": 12, "verified_holdout_images": 6,
                          "minimum_per_class": 2, "all_classes_required": True}}


@app.get("/")
def root() -> FileResponse:
    return FileResponse(WEB_DIR / "index.html")


@app.get("/api/health")
def health() -> dict[str, Any]:
    return {"ok": True, "model_ready": CHECKPOINT.is_file(), "service": "workcell-vision"}


@app.get("/api/summary")
def summary() -> dict[str, Any]:
    coco = get_coco()
    categories = {int(item["id"]): item["name"] for item in coco.get("categories", [])}
    counts = {name: 0 for name in categories.values()}
    for annotation in coco.get("annotations", []):
        name = categories.get(int(annotation["category_id"]), "unknown")
        counts[name] = counts.get(name, 0) + 1
    connection = history_connection()
    try:
        inspections = int(connection.execute("SELECT COUNT(*) FROM inspections").fetchone()[0])
        review_queue = int(connection.execute("SELECT COUNT(*) FROM inspections WHERE status='REVIEW'").fetchone()[0])
    finally:
        connection.close()
    feedback = feedback_state()
    try:
        manifest, _ = resolve_champion(REGISTRY, CHECKPOINT, 42)
        version = int(manifest["version"])
    except (FileNotFoundError, HTTPException):
        version = None
    return {
        "dataset_images": len(coco["images"]), "dataset_annotations": len(coco["annotations"]),
        "class_counts": counts, "inspections": inspections, "review_queue": review_queue,
        "reviewed_examples": feedback["reviewed_examples"],
        "pending_feedback": feedback,
        "model_version": version, "training": TRAINING_STATE,
    }


@app.get("/api/images")
def list_images(limit: int = 24, offset: int = 0) -> dict[str, Any]:
    coco = get_coco()
    categories = {int(item["id"]): item["name"] for item in coco["categories"]}
    annotations_by_image: dict[int, list[dict[str, Any]]] = {}
    for annotation in coco["annotations"]:
        annotations_by_image.setdefault(int(annotation["image_id"]), []).append({
            "id": int(annotation["id"]), "category_id": int(annotation["category_id"]),
            "category": categories.get(int(annotation["category_id"]), "unknown"),
            "bbox": annotation["bbox"], "score": annotation.get("score"),
        })
    images = coco["images"][offset:offset + max(1, min(limit, 100))]
    return {"categories": [{"id": key, "name": value} for key, value in categories.items()],
            "total": len(coco["images"]),
            "items": [{**{key: image.get(key) for key in
                         ("id", "file_name", "width", "height", "source_page", "license_name")},
                       "annotations": annotations_by_image.get(int(image["id"]), [])}
                      for image in images]}


@app.get("/api/images/{image_id}/file")
def image_file(image_id: int) -> FileResponse:
    coco = get_coco()
    image = next((item for item in coco["images"] if int(item["id"]) == image_id), None)
    if image is None:
        raise HTTPException(status_code=404, detail="Image is not in the dataset")
    path = (IMAGE_DIR / image["file_name"]).resolve()
    if IMAGE_DIR.resolve() not in path.parents or not path.is_file():
        raise HTTPException(status_code=404, detail="Image file is missing; regenerate the local dataset")
    return FileResponse(path)


@app.post("/api/detections")
async def detect_upload(
    file: UploadFile = File(...),
    threshold: float = Form(default=0.10),
) -> dict[str, Any]:
    coco = get_coco()
    image = decode_uploaded_image(file)
    clamped_threshold = max(0.01, min(0.95, float(threshold)))
    detections, warning = detect_uploaded_objects(image, coco["categories"], threshold=clamped_threshold)
    return {
        "width": image.width,
        "height": image.height,
        "detector": "google/owlvit-base-patch32",
        "detections": detections,
        "warning": warning,
    }


@app.post("/api/inspections")
async def create_inspection(
    background_tasks: BackgroundTasks,
    file: UploadFile | None = File(default=None),
    image_id: int | None = Form(default=None),
    annotation_id: int | None = Form(default=None),
    bbox: str | None = Form(default=None),
    workcell: str = Form(default="DEMO-CELL-01"),
) -> dict[str, Any]:
    coco = get_coco()
    categories = {int(item["id"]): item["name"] for item in coco["categories"]}
    source = "uploaded"
    saved_path: Path | None = None
    if file is not None:
        if bbox is None:
            image, file_name, image_hash = encode_image(file)
            saved_path = IMAGE_DIR / file_name
            detections, warning = detect_uploaded_objects(image, coco["categories"])
            if not detections:
                saved_path.unlink(missing_ok=True)
                detail = warning or "OWL-ViT did not detect a target object. Draw or provide a bounding box before inspection."
                raise HTTPException(status_code=422, detail=detail)
            box = [float(value) for value in detections[0]["bbox"]]
        else:
            try:
                box = [float(value) for value in json.loads(bbox)]
                if len(box) != 4:
                    raise ValueError("bbox must contain four numbers")
                image, file_name, image_hash = encode_image(file)
            except (ValueError, json.JSONDecodeError) as exc:
                raise HTTPException(status_code=422, detail=f"Invalid bounding box: {exc}") from exc
            saved_path = IMAGE_DIR / file_name
        image_db_id = None
        annotation_db_id = None
        image_metadata = {"width": image.width, "height": image.height}
    else:
        if image_id is None:
            raise HTTPException(status_code=422, detail="Upload an image or select a dataset image")
        image_metadata = next((item for item in coco["images"] if int(item["id"]) == image_id), None)
        if image_metadata is None:
            raise HTTPException(status_code=404, detail="Dataset image not found")
        annotation = next((item for item in coco["annotations"]
                           if (annotation_id is not None and int(item["id"]) == annotation_id)
                           or (annotation_id is None and int(item["image_id"]) == image_id)), None)
        if annotation is None or int(annotation["image_id"]) != image_id:
            raise HTTPException(status_code=404, detail="Choose an annotated object region first")
        box = [float(value) for value in annotation["bbox"]]
        image_db_id, annotation_db_id = image_id, int(annotation["id"])
        file_name = image_metadata["file_name"]
        saved_path = IMAGE_DIR / file_name
        if not saved_path.is_file():
            raise HTTPException(status_code=404, detail="Image file is missing from the local dataset")
        with Image.open(saved_path) as opened:
            image = opened.convert("RGB")
        image_hash = sha256_file(saved_path)
        source = "dataset"
    if not all(math.isfinite(float(value)) for value in box) \
            or box[2] <= 0 or box[3] <= 0 or box[0] < 0 or box[1] < 0 \
            or box[0] + box[2] > image_metadata["width"] \
            or box[1] + box[3] > image_metadata["height"]:
        raise HTTPException(status_code=422, detail="Bounding box must fit inside the image")
    try:
        result = classify(image, box, categories)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    status = "REVIEW" if result["confidence"] < REVIEW_THRESHOLD else "CLASSIFIED"
    connection = history_connection()
    try:
        cursor = connection.execute(
            """INSERT INTO inspections
            (image_id,annotation_id,file_name,source,source_page,license_name,bbox_json,predicted_category_id,
             predicted_category,confidence,status,model_version,image_sha256,workcell,created_at)
            VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (image_db_id, annotation_db_id, file_name, source,
             str(image_metadata.get("source_page") or "Operator-uploaded review sample"),
             str(image_metadata.get("license_name") or "operator supplied"), json.dumps(box),
             result["category_id"], result["category"], result["confidence"], status,
             result["model_version"], image_hash, workcell[:64], utc_now()),
        )
        inspection_id = int(cursor.lastrowid)
        insert_event(connection, inspection_id, status, "model", {
            "category": result["category"], "confidence": result["confidence"],
            "model_version": result["model_version"], "review_threshold": REVIEW_THRESHOLD,
        })
        connection.commit()
    except Exception:
        connection.close()
        if source == "uploaded" and saved_path:
            saved_path.unlink(missing_ok=True)
        raise
    finally:
        try:
            connection.close()
        except Exception:
            pass
    return {"id": inspection_id, "file_name": file_name, "bbox": box, "source": source,
            "predicted_category_id": result["category_id"], "predicted_category": result["category"],
            "confidence": result["confidence"], "status": status,
            "model_version": result["model_version"], "review_threshold": REVIEW_THRESHOLD,
            "image_sha256": image_hash,
            "evidence": {"file_name": file_name,
                         "source_page": image_metadata.get("source_page") or "Operator-uploaded review sample",
                         "license_name": image_metadata.get("license_name") or "operator supplied",
                         "bbox": box, "image_sha256": image_hash},
            "events": [{"status": status, "actor": "model", "at": utc_now()}]}


@app.get("/api/inspections")
def list_inspections(limit: int = 30) -> dict[str, Any]:
    connection = history_connection()
    try:
        rows = connection.execute(
            "SELECT * FROM inspections ORDER BY id DESC LIMIT ?", (max(1, min(limit, 100)),)
        ).fetchall()
        return {"items": [inspection_dict(row) for row in rows]}
    finally:
        connection.close()


def inspection_dict(row: sqlite3.Row) -> dict[str, Any]:
    result = {key: row[key] for key in row.keys() if key not in {"bbox_json"}} | {
        "bbox": json.loads(row["bbox_json"]),
        "feedback_category": row["feedback_category_id"],
    }
    result["evidence"] = {
        "file_name": row["file_name"], "source_page": row["source_page"],
        "license_name": row["license_name"], "bbox": result["bbox"],
        "image_sha256": row["image_sha256"],
    }
    return result


@app.get("/api/inspections/{inspection_id}")
def get_inspection(inspection_id: int) -> dict[str, Any]:
    connection = history_connection()
    try:
        row = connection.execute("SELECT * FROM inspections WHERE id=?", (inspection_id,)).fetchone()
        if row is None:
            raise HTTPException(status_code=404, detail="Inspection not found")
        events = connection.execute(
            "SELECT * FROM inspection_events WHERE inspection_id=? ORDER BY id", (inspection_id,)
        ).fetchall()
        return {**inspection_dict(row), "events": [
            {"status": event["status"], "actor": event["actor"],
             "details": json.loads(event["details_json"]), "at": event["created_at"]}
            for event in events
        ]}
    finally:
        connection.close()


@app.get("/api/inspections/{inspection_id}/image")
def inspection_image(inspection_id: int) -> FileResponse:
    connection = history_connection()
    try:
        row = connection.execute(
            "SELECT file_name FROM inspections WHERE id=?", (inspection_id,)
        ).fetchone()
        if row is None:
            raise HTTPException(status_code=404, detail="Inspection not found")
        path = (IMAGE_DIR / row["file_name"]).resolve()
        if IMAGE_DIR.resolve() not in path.parents or not path.is_file():
            raise HTTPException(status_code=404, detail="Inspection evidence image is missing")
        return FileResponse(path)
    finally:
        connection.close()


@app.post("/api/inspections/{inspection_id}/feedback")
def submit_feedback(inspection_id: int, request: FeedbackRequest,
                    background_tasks: BackgroundTasks) -> dict[str, Any]:
    coco = get_coco()
    categories = {int(item["id"]): item["name"] for item in coco["categories"]}
    if request.category_id not in categories:
        raise HTTPException(status_code=422, detail="Select one of the dataset categories")
    connection = history_connection()
    feedback_connection: sqlite3.Connection | None = None
    try:
        row = connection.execute("SELECT * FROM inspections WHERE id=?", (inspection_id,)).fetchone()
        if row is None:
            raise HTTPException(status_code=404, detail="Inspection not found")
        dataset_image_id, dataset_annotation_id = row["image_id"], row["annotation_id"]
        if row["source"] == "uploaded":
            if row["dataset_annotation_id"] is None:
                dataset_image_id, dataset_annotation_id = append_supplemental_example(
                    inspection=row, category_id=request.category_id
                )
                connection.execute(
                    "UPDATE inspections SET dataset_image_id=?,dataset_annotation_id=? WHERE id=?",
                    (dataset_image_id, dataset_annotation_id, inspection_id),
                )
            else:
                supplemental = load_json(SUPPLEMENTAL_COCO)
                target = next((item for item in supplemental["annotations"]
                               if int(item["id"]) == int(dataset_annotation_id)), None)
                if target is None:
                    raise HTTPException(status_code=500, detail="Reviewed upload record is missing from supplemental COCO")
                target["category_id"] = request.category_id
                from feedback_learning import atomic_json
                atomic_json(SUPPLEMENTAL_COCO, supplemental)
        feedback_connection = connect_store(FEEDBACK_DB)
        validation_path = REGISTRY / "validation_image_ids.json"
        validation_image_ids = set()
        if validation_path.exists():
            validation_image_ids = {int(value) for value in load_json(validation_path)["image_ids"]}
        split_role = "validation" if int(dataset_image_id) in validation_image_ids else "train"
        feedback_connection.execute(
            """INSERT INTO feedback
            (annotation_id,image_id,category_id,predicted_category_id,confidence,bbox_json,
             image_sha256,reviewer,model_version,split_role,created_at) VALUES (?,?,?,?,?,?,?,?,?,?,?)""",
            (int(dataset_annotation_id), int(dataset_image_id), request.category_id,
             row["predicted_category_id"], row["confidence"], row["bbox_json"],
             row["image_sha256"], request.reviewer, f"v{int(row['model_version']):03d}",
             split_role, utc_now()),
        )
        feedback_connection.commit()
        connection.execute(
            """UPDATE inspections SET feedback_category_id=?,reviewer=?,feedback_note=?,status='FEEDBACK_RECORDED'
            WHERE id=?""",
            (request.category_id, request.reviewer, request.note, inspection_id),
        )
        insert_event(connection, inspection_id, "FEEDBACK_RECORDED", request.reviewer, {
            "corrected_category": categories[request.category_id], "note": request.note,
        })
        connection.commit()
    finally:
        if feedback_connection:
            feedback_connection.close()
        connection.close()
    training = schedule_candidate_if_ready(background_tasks)
    return {"ok": True, "inspection_id": inspection_id,
            "corrected_category": categories[request.category_id], "training": training}


@app.get("/api/model")
def model_status() -> dict[str, Any]:
    try:
        manifest, checkpoint = resolve_champion(REGISTRY, CHECKPOINT, 42)
        version = int(manifest["version"])
    except (FileNotFoundError, HTTPException, RuntimeError):
        version, checkpoint = None, None
    feedback = feedback_state()
    return {"version": version, "checkpoint": str(checkpoint) if checkpoint else None,
            **feedback,
            "promotion_threshold": {"annotations": 12, "images": 8,
                                    "verified_holdout_annotations": 12,
                                    "verified_holdout_images": 6, "minimum_per_class": 2,
                                    "all_classes_required": True},
            "training": TRAINING_STATE}


@app.get("/api/procedures")
def procedures() -> dict[str, Any]:
    from rag_service import list_procedures
    return {"items": list_procedures(ROOT / "knowledge" / "procedures")}


@app.post("/api/assistant/query")
def assistant_query(request: AssistantRequest) -> dict[str, Any]:
    question = request.question.strip()
    if not question:
        raise HTTPException(status_code=422, detail="Question must not be blank")
    from rag_service import answer_query
    try:
        return answer_query(question, ROOT, ANNOTATIONS, FEEDBACK_DB, HISTORY_DB, REGISTRY,
                            use_llm=request.use_llm)
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
