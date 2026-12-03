from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
import requests
from PIL import Image
from playwright.sync_api import sync_playwright
from transformers import pipeline


def collect_images(start_urls: list[str], output_dir: Path, limit: int, delay: float = 1.0) -> list[Path]:

    output_dir.mkdir(parents=True, exist_ok=True)
    seen: set[str] = set()
    saved: list[Path] = []
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        page = browser.new_page(viewport={"width": 1440, "height": 1000})
        for start_url in start_urls:
            page.goto(start_url, wait_until="domcontentloaded", timeout=60000)
            for _ in range(12):
                urls = page.locator("img").evaluate_all(
                    "els => els.map(e => e.currentSrc || e.src).filter(Boolean)"
                )
                for url in urls:
                    if url in seen or url.startswith("data:"):
                        continue
                    seen.add(url)
                    try:
                        response = requests.get(url, timeout=25, headers={"User-Agent": "AugleAssessment/1.0"})
                        response.raise_for_status()
                        path = output_dir / f"image_{len(saved):04d}.jpg"
                        path.write_bytes(response.content)
                        with Image.open(path) as image:
                            image.verify()
                        saved.append(path)
                        if len(saved) >= limit:
                            browser.close()
                            return saved
                    except Exception:
                        continue
                next_button = page.locator('a[rel="next"], button[aria-label*="Next"]').first
                if next_button.count() == 0 or not next_button.is_visible():
                    break
                next_button.click()
                page.wait_for_load_state("domcontentloaded")
                time.sleep(delay)
        browser.close()
    return saved


def annotate(image_paths: list[Path], output_dir: Path, labels: list[str], threshold: float,
             image_dir: Path | None = None) -> Path:

    detector = pipeline(" zero-shot-object-detection".strip(), model="google/owlvit-base-patch32")
    categories = [{"id": i + 1, "name": name, "supercategory": "object"} for i, name in enumerate(labels)]
    label_to_id = {c["name"]: c["id"] for c in categories}
    images, annotations = [], []
    ann_id = 1
    for image_id, path in enumerate(image_paths, 1):
        with Image.open(path) as im:
            im = im.convert("RGB")
            width, height = im.size
            predictions = detector(im, candidate_labels=labels, threshold=threshold)
        images.append({"id": image_id, "file_name": path.name, "width": width, "height": height})
        for pred in predictions:
            box = pred["box"]
            x0, y0 = max(0, box["xmin"]), max(0, box["ymin"])
            x1, y1 = min(width, box["xmax"]), min(height, box["ymax"])
            bw, bh = x1 - x0, y1 - y0
            if bw <= 0 or bh <= 0:
                continue
            annotations.append({
                "id": ann_id, "image_id": image_id, "category_id": label_to_id[pred["label"]],
                "bbox": [float(x0), float(y0), float(bw), float(bh)],
                "area": float(bw * bh), "iscrowd": 0, "score": float(pred["score"]),
                "segmentation": [],
            })
            ann_id += 1
    dataset = {"info": {"description": "Augle AI assessment dataset", "version": "1.0"},
               "licenses": [], "images": images, "annotations": annotations, "categories": categories}
    output_dir.mkdir(parents=True, exist_ok=True)
    target = output_dir / "annotations.json"
    target.write_text(json.dumps(dataset, indent=2), encoding="utf-8")
    validate_coco(target, image_dir or output_dir)
    return target


def validate_coco(annotation_file: Path, image_dir: Path) -> None:
    data = json.loads(annotation_file.read_text(encoding="utf-8"))
    image_ids = {image["id"] for image in data["images"]}
    category_ids = {category["id"] for category in data["categories"]}
    image_by_id = {image["id"]: image for image in data["images"]}
    if len(image_ids) != len(data["images"]) or len(category_ids) != len(data["categories"]):
        raise ValueError("COCO image and category IDs must be unique")
    annotation_ids = [ann.get("id") for ann in data["annotations"]]
    if None in annotation_ids or len(set(annotation_ids)) != len(annotation_ids):
        raise ValueError("COCO annotation IDs must be present and unique")
    for image in data["images"]:
        path = image_dir / image["file_name"]
        if not path.exists():
            raise ValueError(f"Missing image: {path}")
        with Image.open(path) as im:
            if im.size != (image["width"], image["height"]):
                raise ValueError(f"Image dimensions changed: {path}")
    for ann in data["annotations"]:
        if ann["image_id"] not in image_ids or ann["category_id"] not in category_ids:
            raise ValueError(f"Invalid foreign key in annotation {ann['id']}")
        x, y, w, h = ann["bbox"]
        image = image_by_id[ann["image_id"]]
        if (not isinstance(ann.get("segmentation"), list) or w <= 0 or h <= 0 or x < 0 or y < 0
                or x + w > image["width"] or y + h > image["height"]):
            raise ValueError(f"Invalid bounding box in annotation {ann['id']}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", nargs="+", required=True, help="One or more gallery pages whose images you may use")
    parser.add_argument("--limit", type=int, default=150)
    parser.add_argument("--images", type=Path, default=Path("data/images"))
    parser.add_argument("--annotations", type=Path, default=Path("data"))
    parser.add_argument("--labels", nargs="+", default=["industrial robotic arm", "robotic arm"])
    parser.add_argument("--threshold", type=float, default=0.12)
    args = parser.parse_args()
    files = collect_images(args.url, args.images, args.limit)
    if len(files) < args.limit:
        print(f"Collected {len(files)} images (target was {args.limit}); add gallery pages or adjust source.")
    print(f"COCO annotations: {annotate(files, args.annotations, args.labels, args.threshold, args.images)}")


if __name__ == "__main__":
    main()
