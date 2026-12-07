from __future__ import annotations

import argparse
import json
from pathlib import Path
from shutil import copy2
from typing import Any

from PIL import Image


def merge(base_file: Path, base_images: Path, extension_file: Path,
          extension_images: Path, minimum_dimension: int = 640) -> dict[str, Any]:
    base = json.loads(base_file.read_text(encoding="utf-8"))
    extra = json.loads(extension_file.read_text(encoding="utf-8"))
    base["licenses"] = base.get("licenses", [])
    license_by_key = {(item.get("name", ""), item.get("url", "")): int(item["id"])
                      for item in base["licenses"]}
    category_by_name = {item["name"]: int(item["id"]) for item in base["categories"]}
    for category in extra.get("categories", []):
        if category["name"] not in category_by_name:
            new_id = max(category_by_name.values(), default=0) + 1
            copied = {**category, "id": new_id}
            base["categories"].append(copied)
            category_by_name[copied["name"]] = new_id
    extra_licenses = {int(item["id"]): item for item in extra.get("licenses", [])}
    source_pages = {image.get("source_page") for image in base["images"] if image.get("source_page")}
    existing_hashes: set[str] = set()
    for image in base["images"]:
        path = base_images / image["file_name"]
        if path.exists():
            import hashlib
            existing_hashes.add(hashlib.sha256(path.read_bytes()).hexdigest())
    next_image_id = max((int(item["id"]) for item in base["images"]), default=0) + 1
    next_annotation_id = max((int(item["id"]) for item in base["annotations"]), default=0) + 1
    next_file_number = max(
        (int(path.stem.split("_")[-1]) for path in base_images.glob("image_*.jpg")
         if path.stem.split("_")[-1].isdigit()), default=-1
    ) + 1
    image_id_map: dict[int, int] = {}
    added = skipped = 0
    import hashlib
    for image in extra["images"]:
        source_page = image.get("source_page")
        source_path = extension_images / image["file_name"]
        if not source_path.is_file():
            skipped += 1
            continue
        if source_page and source_page in source_pages:
            skipped += 1
            continue
        digest = hashlib.sha256(source_path.read_bytes()).hexdigest()
        if digest in existing_hashes:
            skipped += 1
            continue
        with Image.open(source_path) as picture:
            width, height = picture.size
        if max(width, height) < minimum_dimension:
            skipped += 1
            continue
        while True:
            new_name = f"image_{next_file_number:04d}.jpg"
            next_file_number += 1
            if not (base_images / new_name).exists():
                break
        copy2(source_path, base_images / new_name)
        new_image_id = next_image_id
        next_image_id += 1
        image_id_map[int(image["id"])] = new_image_id
        copied_image = {**image, "id": new_image_id, "file_name": new_name,
                        "width": width, "height": height}
        license_id = image.get("license")
        if license_id is not None and int(license_id) in extra_licenses:
            license_item = extra_licenses[int(license_id)]
            key = (license_item.get("name", ""), license_item.get("url", ""))
            if key not in license_by_key:
                new_license_id = max(license_by_key.values(), default=0) + 1
                license_by_key[key] = new_license_id
                base["licenses"].append({"id": new_license_id, "name": key[0], "url": key[1]})
            copied_image["license"] = license_by_key[key]
        elif "license" in copied_image:
            copied_image.pop("license")
        base["images"].append(copied_image)
        if source_page:
            source_pages.add(source_page)
        existing_hashes.add(digest)
        added += 1
    annotations_by_image: dict[int, list[dict[str, Any]]] = {}
    for annotation in extra["annotations"]:
        annotations_by_image.setdefault(int(annotation["image_id"]), []).append(annotation)
    for old_image_id, annotations in annotations_by_image.items():
        new_image_id = image_id_map.get(old_image_id)
        if new_image_id is None:
            continue
        for annotation in annotations:
            category = next((item for item in extra["categories"]
                             if int(item["id"]) == int(annotation["category_id"])), None)
            if category is None:
                continue
            base["annotations"].append({**annotation, "id": next_annotation_id,
                                        "image_id": new_image_id,
                                        "category_id": category_by_name[category["name"]]})
            next_annotation_id += 1
    base["info"] = {**base.get("info", {}), "description": "Augle AI industrial vision dataset",
                    "version": "2.0"}
    temporary = base_file.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(base, indent=2), encoding="utf-8")
    temporary.replace(base_file)
    return {"images": len(base["images"]), "annotations": len(base["annotations"]),
            "added_images": added, "skipped_images": skipped,
            "category_counts": {
                name: sum(1 for item in base["annotations"]
                          if category_by_name.get(name) == int(item["category_id"]))
                for name in category_by_name
            }}


def main() -> None:
    parser = argparse.ArgumentParser(description="Merge new annotated images into the local COCO dataset")
    parser.add_argument("--base-annotations", type=Path, default=Path("outputs/highres_data/annotations.json"))
    parser.add_argument("--base-images", type=Path, default=Path("outputs/highres_images"))
    parser.add_argument("--extension-annotations", type=Path, required=True)
    parser.add_argument("--extension-images", type=Path, required=True)
    parser.add_argument("--min-dimension", type=int, default=640)
    args = parser.parse_args()
    print(json.dumps(merge(args.base_annotations, args.base_images,
                           args.extension_annotations, args.extension_images,
                           args.min_dimension), indent=2))


if __name__ == "__main__":
    main()
