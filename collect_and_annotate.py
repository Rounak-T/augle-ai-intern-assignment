from __future__ import annotations

import argparse
import html
import json
import re
from io import BytesIO
from pathlib import Path
from urllib.parse import unquote, urlparse

import requests
from PIL import Image
from playwright.sync_api import sync_playwright
from transformers import pipeline


API_URL = "https://commons.wikimedia.org/w/api.php"
USER_AGENT = "AugleAssessment/1.1 (https://github.com/Rounak-T/augle-ai-intern-assignment)"

# Keep one canonical COCO category while letting OWL-ViT try common names for
# the same physical end-effector. Multiple prompts can find the same object,
# so overlapping boxes are deduplicated below.
LABEL_PROMPTS = {
    "robot gripper": ("robot gripper", "robotic gripper", "robot end effector", "gripper"),
}


def box_iou(left: dict, right: dict) -> float:
    x0, y0 = max(left["xmin"], right["xmin"]), max(left["ymin"], right["ymin"])
    x1, y1 = min(left["xmax"], right["xmax"]), min(left["ymax"], right["ymax"])
    intersection = max(0, x1 - x0) * max(0, y1 - y0)
    left_area = max(0, left["xmax"] - left["xmin"]) * max(0, left["ymax"] - left["ymin"])
    right_area = max(0, right["xmax"] - right["xmin"]) * max(0, right["ymax"] - right["ymin"])
    return intersection / max(left_area + right_area - intersection, 1e-8)


def clean_metadata(value: str) -> str:

    return html.unescape(re.sub(r"<[^>]+>", " ", value or "")).strip()


def collect_file_pages(start_urls: list[str]) -> list[str]:

    file_pages: list[str] = []
    seen: set[str] = set()
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        page = browser.new_page(viewport={"width": 1440, "height": 1000})
        for start_url in start_urls:
            print(f"Scanning Commons gallery: {start_url}", flush=True)
            page.goto(start_url, wait_until="domcontentloaded", timeout=60000)
            for _ in range(20):
                links = page.locator('a[href*="/wiki/File:"]').evaluate_all(
                    "els => els.map(a => a.href).filter(Boolean)"
                )
                for link in links:
                    canonical = link.split("#", 1)[0]
                    if canonical not in seen:
                        seen.add(canonical)
                        file_pages.append(canonical)
                next_button = page.locator(
                    'a[rel="next"], a.mw-nextlink, button[aria-label*="Next"]'
                ).first
                if next_button.count() == 0 or not next_button.is_visible():
                    break
                next_button.click()
                page.wait_for_load_state("domcontentloaded")
        browser.close()
    print(f"Discovered {len(file_pages)} distinct Wikimedia file pages", flush=True)
    return file_pages


def resolve_commons_files(session: requests.Session, file_pages: list[str],
                          min_dimension: int) -> list[dict]:
 
    titles: list[str] = []
    page_by_title: dict[str, str] = {}
    for file_page in file_pages:
        path = urlparse(file_page).path
        if "/wiki/File:" not in path:
            continue
        title = "File:" + unquote(path.split("/wiki/File:", 1)[1]).replace("_", " ")
        if title not in page_by_title:
            titles.append(title)
            page_by_title[title] = file_page

    records: list[dict] = []
    batch_size = 20
    for start in range(0, len(titles), batch_size):
        batch = titles[start:start + batch_size]
        print(f"Resolving file metadata {start + 1}-{start + len(batch)} of {len(titles)}", flush=True)
        response = session.get(API_URL, params={
            "action": "query", "format": "json", "formatversion": 2,
            "titles": "|".join(batch), "prop": "imageinfo",
            "iiprop": "url|size|extmetadata", "iiurlwidth": 1600,
            "iiextmetadatafilter": "LicenseShortName|LicenseUrl|Artist|Credit|AttributionRequired",
        }, timeout=40)
        response.raise_for_status()
        for page_data in response.json().get("query", {}).get("pages", []):
            image_infos = page_data.get("imageinfo", [])
            if not image_infos:
                continue
            info = image_infos[0]
            width, height = info.get("width", 0), info.get("height", 0)
            if max(width, height) < min_dimension:
                continue
            download_url = info.get("thumburl") or info.get("url")
            if not download_url:
                continue
            metadata = info.get("extmetadata", {})
            records.append({
                "title": page_data.get("title", ""),
                "source_page": page_by_title.get(page_data.get("title", ""), ""),
                "download_url": download_url,
                "original_width": width,
                "original_height": height,
                "license": clean_metadata(metadata.get("LicenseShortName", {}).get("value", "")),
                "license_url": clean_metadata(metadata.get("LicenseUrl", {}).get("value", "")),
                "author": clean_metadata(metadata.get("Artist", {}).get("value", "")),
                "credit": clean_metadata(metadata.get("Credit", {}).get("value", "")),
                "attribution_required": clean_metadata(metadata.get("AttributionRequired", {}).get("value", "")),
            })
    return records


def collect_images(start_urls: list[str], output_dir: Path, limit: int,
                   min_dimension: int = 640) -> list[Path]:
  
    output_dir.mkdir(parents=True, exist_ok=True)
    session = requests.Session()
    session.headers.update({"User-Agent": USER_AGENT})
    records = resolve_commons_files(session, collect_file_pages(start_urls), min_dimension)
    print(f"{len(records)} candidates meet the {min_dimension}px source-size threshold", flush=True)
    saved: list[Path] = []
    provenance: list[dict] = []
    seen_downloads: set[str] = set()
    for record in records:
        if record["download_url"] in seen_downloads:
            continue
        seen_downloads.add(record["download_url"])
        try:
            response = session.get(record["download_url"], timeout=40)
            response.raise_for_status()
            with Image.open(BytesIO(response.content)) as image:
                image.load()
                width, height = image.size
                if max(width, height) < min_dimension:
                    continue
                path = output_dir / f"image_{len(saved):04d}.jpg"
                image.convert("RGB").save(path, format="JPEG", quality=95)
            record["width"], record["height"] = width, height
            record["file_name"] = path.name
            saved.append(path)
            provenance.append(record)
            if len(saved) % 25 == 0:
                print(f"Downloaded {len(saved)}/{limit} high-resolution images", flush=True)
            if len(saved) >= limit:
                break
        except (requests.RequestException, OSError, ValueError):
            continue
    manifest = output_dir.parent / "provenance.json"
    manifest.write_text(json.dumps(provenance, indent=2), encoding="utf-8")
    return saved


def build_prompt_map(labels: list[str]) -> dict[str, str]:
    return {
        prompt: label
        for label in labels
        for prompt in LABEL_PROMPTS.get(label, (label,))
    }


def detect_image_objects(
    image: Image.Image,
    labels: list[str],
    threshold: float = 0.12,
    detector=None,
) -> list[dict]:
    """Run OWL-ViT zero-shot detection on an image and return deduplicated COCO boxes."""
    if not labels:
        return []
    if detector is None:
        detector = pipeline("zero-shot-object-detection", model="google/owlvit-base-patch32")
    rgb = image.convert("RGB")
    width, height = rgb.size
    prompt_to_label = build_prompt_map(labels)
    predictions = detector(rgb, candidate_labels=list(prompt_to_label), threshold=threshold)
    normalized: list[dict] = []
    for prediction in sorted(predictions, key=lambda item: item["score"], reverse=True):
        label = prompt_to_label[prediction["label"]]
        box = prediction["box"]
        if any(
            previous["label"] == label and box_iou(previous["_raw_box"], box) >= 0.5
            for previous in normalized
        ):
            continue
        x0, y0 = max(0.0, float(box["xmin"])), max(0.0, float(box["ymin"]))
        x1, y1 = min(float(width), float(box["xmax"])), min(float(height), float(box["ymax"]))
        bw, bh = x1 - x0, y1 - y0
        if bw <= 0 or bh <= 0:
            continue
        normalized.append({
            "label": label,
            "score": float(prediction["score"]),
            "bbox": [x0, y0, bw, bh],
            "_raw_box": box,
        })
    for item in normalized:
        item.pop("_raw_box", None)
    return normalized


def annotate(image_paths: list[Path], output_dir: Path, labels: list[str], threshold: float,
             image_dir: Path | None = None) -> Path:

    detector = pipeline("zero-shot-object-detection", model="google/owlvit-base-patch32")
    categories = [{"id": i + 1, "name": name, "supercategory": "object"} for i, name in enumerate(labels)]
    label_to_id = {c["name"]: c["id"] for c in categories}
    provenance_path = (image_dir or output_dir) / ".." / "provenance.json"
    provenance_data = json.loads(provenance_path.read_text(encoding="utf-8")) if provenance_path.exists() else []
    provenance_by_file = {item["file_name"]: item for item in provenance_data if "file_name" in item}
    license_ids: dict[tuple[str, str], int] = {}
    licenses: list[dict] = []
    for source in provenance_data:
        license_name, license_url = source.get("license", ""), source.get("license_url", "")
        if license_name:
            key = (license_name, license_url)
            if key not in license_ids:
                license_ids[key] = len(licenses) + 1
                licenses.append({"id": license_ids[key], "name": license_name, "url": license_url})
    images, annotations = [], []
    ann_id = 1
    for image_id, path in enumerate(image_paths, 1):
        with Image.open(path) as im:
            im = im.convert("RGB")
            width, height = im.size
            normalized_predictions = detect_image_objects(im, labels, threshold, detector=detector)
        image_record = {"id": image_id, "file_name": path.name, "width": width, "height": height}
        source = provenance_by_file.get(path.name, {})
        for source_key in ("source_page", "license_url", "author", "credit"):
            if source.get(source_key):
                image_record[source_key] = source[source_key]
        if source.get("license"):
            image_record["license"] = license_ids[(source["license"], source.get("license_url", ""))]
            image_record["license_name"] = source["license"]
        images.append(image_record)
        for pred in normalized_predictions:
            bw, bh = pred["bbox"][2], pred["bbox"][3]
            annotations.append({
                "id": ann_id, "image_id": image_id, "category_id": label_to_id[pred["label"]],
                "bbox": pred["bbox"],
                "area": float(bw * bh), "iscrowd": 0, "score": float(pred["score"]),
                "segmentation": [],
            })
            ann_id += 1
    dataset = {"info": {"description": "Augle AI assessment dataset", "version": "1.0"},
               "licenses": licenses, "images": images, "annotations": annotations, "categories": categories}
    output_dir.mkdir(parents=True, exist_ok=True)
    target = output_dir / "annotations.json"
    target.write_text(json.dumps(dataset, indent=2), encoding="utf-8")
    validate_coco(target, image_dir or output_dir)
    return target


def validate_coco(annotation_file: Path, image_dir: Path) -> None:
    data = json.loads(annotation_file.read_text(encoding="utf-8"))
    image_ids = {image["id"] for image in data["images"]}
    category_ids = {category["id"] for category in data["categories"]}
    license_ids = {license_item["id"] for license_item in data.get("licenses", [])}
    image_by_id = {image["id"]: image for image in data["images"]}
    if len(image_ids) != len(data["images"]) or len(category_ids) != len(data["categories"]):
        raise ValueError("COCO image and category IDs must be unique")
    annotation_ids = [ann.get("id") for ann in data["annotations"]]
    if None in annotation_ids or len(set(annotation_ids)) != len(annotation_ids):
        raise ValueError("COCO annotation IDs must be present and unique")
    for image in data["images"]:
        if image.get("license") is not None and image["license"] not in license_ids:
            raise ValueError(f"Unknown license ID on image {image['id']}")
        path = image_dir / image["file_name"]
        if not path.exists():
            raise ValueError(f"Missing image: {path}")
        with Image.open(path) as im:
            if im.size != (image["width"], image["height"]):
                raise ValueError(f"Image dimensions changed: {path}")
    for ann in data["annotations"]:
        if ann["image_id"] not in image_ids or ann["category_id"] not in category_ids:
            raise ValueError(f"Invalid foreign key in annotation {ann['id']}")
        if not isinstance(ann.get("bbox"), list) or len(ann["bbox"]) != 4:
            raise ValueError(f"Annotation {ann['id']} must have a four-value COCO bbox")
        x, y, w, h = ann["bbox"]
        image = image_by_id[ann["image_id"]]
        if (not isinstance(ann.get("segmentation"), list) or w <= 0 or h <= 0 or x < 0 or y < 0
                or x + w > image["width"] or y + h > image["height"]):
            raise ValueError(f"Invalid bounding box in annotation {ann['id']}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", nargs="+", required=True,
                        help="Wikimedia Commons category pages whose files you may use")
    parser.add_argument("--limit", type=int, default=150)
    parser.add_argument("--min-dimension", type=int, default=640,
                        help="Minimum longest edge, in pixels, for accepted images")
    parser.add_argument("--images", type=Path, default=Path("data/images"))
    parser.add_argument("--annotations", type=Path, default=Path("data"))
    parser.add_argument("--labels", nargs="+", default=["industrial robotic arm", "robotic arm"])
    parser.add_argument("--threshold", type=float, default=0.12)
    args = parser.parse_args()
    if args.limit < 1 or args.min_dimension < 1:
        parser.error("--limit and --min-dimension must be positive")
    files = collect_images(args.url, args.images, args.limit, args.min_dimension)
    if not files:
        raise RuntimeError(f"No images at least {args.min_dimension}px on the long edge were collected")
    if len(files) < args.limit:
        print(f"Collected {len(files)} images (target was {args.limit}); add gallery pages or adjust source.")
    print(f"COCO annotations: {annotate(files, args.annotations, args.labels, args.threshold, args.images)}")


if __name__ == "__main__":
    main()
