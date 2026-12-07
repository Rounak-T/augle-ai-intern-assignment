from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

from joblib import dump, load

from llm_auditor import build_vector_store, dataset_statistics, load_documents, retrieve


ROOT = Path(__file__).resolve().parent
ANNOTATIONS = ROOT / "outputs" / "highres_data" / "annotations.json"
METRICS = ROOT / "outputs" / "highres_training_guarded" / "metrics.json"
INDEX = ROOT / "outputs" / "highres_training_guarded" / "auditor_index.joblib"


def read_coco() -> dict[str, Any]:
    if not ANNOTATIONS.exists():
        raise FileNotFoundError(
            f"Dataset not found: {ANNOTATIONS}\n"
        )
    return json.loads(ANNOTATIONS.read_text(encoding="utf-8"))


def get_vector_store() -> tuple[list[str], dict[str, Any]]:
    docs, _ = load_documents(ANNOTATIONS, METRICS)
    INDEX.parent.mkdir(parents=True, exist_ok=True)
    if INDEX.exists():
        vector_store = load(INDEX)
        if vector_store.get("documents") == docs:
            return docs, vector_store
    vector_store = build_vector_store(docs)
    dump(vector_store, INDEX)
    return docs, vector_store


def show_dataset_summary() -> None:
    coco = read_coco()
    category_names = {item["id"]: item["name"] for item in coco.get("categories", [])}
    counts = {name: 0 for name in category_names.values()}
    for annotation in coco.get("annotations", []):
        name = category_names.get(annotation.get("category_id"), "unknown")
        counts[name] = counts.get(name, 0) + 1
    image_count = len(coco.get("images", []))
    box_count = len(coco.get("annotations", []))
    print("\nHIGH-RESOLUTION DATASET")
    print(f"Images: {image_count} | Annotations: {box_count}")
    for name, count in counts.items():
        print(f"  {name}: {count}")


def show_training_summary() -> None:
    if not METRICS.exists():
        print(f"Training metrics not found: {METRICS}")
        return
    metrics = json.loads(METRICS.read_text(encoding="utf-8"))
    if not metrics:
        print("Training metrics file is empty.")
        return
    best = min(metrics, key=lambda item: item["val_loss"])
    checkpoint = ROOT / "outputs" / "highres_training_guarded" / "best_model.pt"
    print("\nPYTORCH TRAINING")
    print(f"Epochs recorded: {len(metrics)}")
    print(f"Best validation loss: {best['val_loss']:.4f} (epoch {best['epoch']})")
    print(f"Validation accuracy at that epoch: {best['val_accuracy']:.1%}")
    print(f"Checkpoint available: {'yes' if checkpoint.exists() else 'no'}")


def show_offline_audit() -> None:
    coco = read_coco()
    _, vector_store = get_vector_store()
    scenarios = [
        ("Is the class distribution imbalanced?", None),
        ("Which boxes cover less than 20% of their image area?", 0.20),
    ]
    for question, area_limit in scenarios:
        evidence = retrieve(question, vector_store, top_k=3)
        print(f"\nQuestion: {question}")
        print(f"Retrieved evidence records: {len(evidence)}")
        image_names = []
        for raw in evidence:
            record = json.loads(raw)
            image = record.get("image", {})
            filename = image.get("file_name")
            if filename and filename not in image_names:
                image_names.append(filename)
        if image_names:
            print("Evidence images: " + ", ".join(image_names[:3]))

        stats = dataset_statistics(coco, area_limit or 0.001)
        if area_limit is None:
            print("Python tool result:")
            print(f"  images={stats['image_count']}, annotations={stats['annotation_count']}")
            print(f"  class counts={stats['category_counts']}")
            print(f"  imbalance ratio={stats['imbalance_ratio']:.2f}:1")
        else:
            matches = stats["suspicious_small_boxes"]
            print(f"Python tool result: {len(matches)} annotation entries below 20% area")
            for item in matches[:3]:
                print(f"  {item['image']}: {item['category']} ({item['area_fraction']:.1%})")


def run_live_gemini() -> None:
    if input("Type RUN to continue: ").strip() != "RUN":
        print("Skipped.")
        return
    command = [
        sys.executable,
        str(ROOT / "llm_auditor.py"),
        "--annotations", str(ANNOTATIONS),
        "--metrics", str(METRICS),
        "--index", str(INDEX),
        "--demo", "--llm",
    ]
    result = subprocess.run(command, cwd=ROOT, check=False)
    if result.returncode:
        print("Gemini run ended with an error.")


def run_operator_feedback() -> None:
    command = [
        sys.executable,
        str(ROOT / "feedback_learning.py"),
        "review",
    ]
    subprocess.run(command, cwd=ROOT, check=False)


def show_model_feedback_status() -> None:
    command = [
        sys.executable,
        str(ROOT / "feedback_learning.py"),
        "status",
    ]
    subprocess.run(command, cwd=ROOT, check=False)


def main() -> None:
    print("Demo")
    print("1. Dataset summary")
    print("2. Training results")
    print("3. Dataset Audit with AI Tool Calling (Offline)")
    print("4. Dataset Audit with AI Tool Calling)")
    print("5. Review model predictions and collect operator feedback")
    print("6. Model feedback and champion status")
    print("Q. Quit")
    while True:
        choice = input("\nChoose an option: ").strip().lower()
        try:
            if choice == "1":
                show_dataset_summary()
            elif choice == "2":
                show_training_summary()
            elif choice == "3":
                show_offline_audit()
            elif choice == "4":
                run_live_gemini()
            elif choice == "5":
                run_operator_feedback()
            elif choice == "6":
                show_model_feedback_status()
            elif choice in {"q", "quit", "exit"}:
                print("Demo ended.")
                return
            else:
                print("Choose 1, 2, 3, 4, 5, 6, or Q.")
        except (FileNotFoundError, json.JSONDecodeError, KeyError, ValueError) as exc:
            print(f"Could not load demo data: {exc}")


if __name__ == "__main__":
    main()
