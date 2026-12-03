from __future__ import annotations

import json
import random
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset


class CocoObjectDataset(Dataset):

    def __init__(self, annotation_file: str | Path, image_dir: str | Path,
                 image_size: int = 128, augment: bool = False) -> None:
        self.image_dir = Path(image_dir)
        self.image_size = image_size
        self.augment = augment
        coco = json.loads(Path(annotation_file).read_text(encoding="utf-8"))
        self.images = {item["id"]: item for item in coco["images"]}
        self.categories = {item["id"]: item["name"] for item in coco["categories"]}
        self.class_ids = {category_id: i for i, category_id in enumerate(sorted(self.categories))}
        self.samples = [ann for ann in coco["annotations"] if ann["image_id"] in self.images]
        if not self.samples:
            raise ValueError("COCO file contains no object annotations")

    def __len__(self) -> int:
        return len(self.samples)

    def _augment(self, image: np.ndarray, box: tuple[int, int, int, int]) -> tuple[np.ndarray, tuple[int, int, int, int]]:
        h, w = image.shape[:2]
        x, y, bw, bh = box
        if random.random() < 0.5:
            image = cv2.flip(image, 1)
            x = w - x - bw
        angle = random.uniform(-8, 8)
        matrix = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
        image = cv2.warpAffine(image, matrix, (w, h), borderMode=cv2.BORDER_REFLECT_101)
        corners = np.array([[x, y, 1], [x + bw, y, 1], [x, y + bh, 1], [x + bw, y + bh, 1]])
        moved = corners @ matrix.T
        low = np.floor(moved.min(axis=0)).astype(int)
        high = np.ceil(moved.max(axis=0)).astype(int)
        x0, y0 = max(0, min(low[0], w - 1)), max(0, min(low[1], h - 1))
        x1, y1 = max(x0 + 1, min(high[0], w)), max(y0 + 1, min(high[1], h))
        return image, (x0, y0, max(1, x1-x0), max(1, y1-y0))

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        ann = self.samples[index]
        meta = self.images[ann["image_id"]]
        path = self.image_dir / meta["file_name"]
        if not path.exists():
            raise FileNotFoundError(path)
        # Pillow covers GIF and palette images that OpenCV may not decode.
        with Image.open(path) as source:
            rgb = np.asarray(source.convert("RGB"))
        image = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        h, w = image.shape[:2]
        x, y, bw, bh = map(int, ann["bbox"])
        x, y = max(0, min(x, w - 1)), max(0, min(y, h - 1))
        bw, bh = max(1, min(bw, w-x)), max(1, min(bh, h-y))
        if self.augment:
            image, (x, y, bw, bh) = self._augment(image, (x, y, bw, bh))
        crop = image[y:y+bh, x:x+bw]
        crop = cv2.resize(crop, (self.image_size, self.image_size), interpolation=cv2.INTER_AREA)
        crop = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        crop = (crop - 0.5) / 0.5
        tensor = torch.from_numpy(crop.transpose(2, 0, 1).copy())
        label = torch.tensor(self.class_ids[ann["category_id"]], dtype=torch.long)
        return tensor, label


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--annotations", default="data/annotations.json")
    p.add_argument("--images", default="data/images")
    args = p.parse_args()
    ds = CocoObjectDataset(args.annotations, args.images)
    print(f"{len(ds)} object crops across {len(ds.class_ids)} classes; sample shape={tuple(ds[0][0].shape)}")
