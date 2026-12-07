from __future__ import annotations

"""Create a small, clearly synthetic local fixture for a fresh-clone UI demo."""

import json
import math
import random
import subprocess
import sys
from pathlib import Path

from PIL import Image, ImageDraw


ROOT = Path(__file__).resolve().parent
FIXTURE = ROOT / "outputs" / "demo_fixture"
IMAGE_DIR = FIXTURE / "images"
ANNOTATIONS = FIXTURE / "annotations.json"
TRAINING = FIXTURE / "training"
CLASSES = ["industrial robotic arm", "robotic arm", "robot gripper"]


def draw_robot(draw: ImageDraw.ImageDraw, category: int, seed: int) -> None:
    rng = random.Random(seed)
    base_x, base_y = rng.randint(170, 220), rng.randint(220, 255)
    scale = rng.uniform(0.82, 1.1)
    joint_radius = max(8, int(12 * scale))
    color = rng.choice(["#92e4c1", "#7ec9ab", "#b0ebcb"] if category == 1
                         else ["#edc27a", "#dfad68", "#f0cf91"])
    if category == 3:
        center_x, center_y = 240, 155
        draw.rounded_rectangle((center_x-54, center_y-62, center_x+54, center_y+24),
                               radius=14, fill="#536b68", outline="#a8d9c4", width=4)
        draw.ellipse((center_x-15, center_y-32, center_x+15, center_y-2),
                     fill="#293c3f", outline="#c5e8d4", width=3)
        draw.line((center_x-34, center_y+12, center_x-53, center_y+68),
                  fill="#c5e8d4", width=10)
        draw.line((center_x+34, center_y+12, center_x+53, center_y+68),
                  fill="#c5e8d4", width=10)
        draw.line((center_x-53, center_y+68, center_x-32, center_y+78),
                  fill="#c5e8d4", width=7)
        draw.line((center_x+53, center_y+68, center_x+32, center_y+78),
                  fill="#c5e8d4", width=7)
        return
    draw.rounded_rectangle((base_x-42, base_y+12, base_x+42, base_y+29),
                           radius=6, fill="#384c4c", outline="#78928a", width=2)
    if category == 1:
        angles = [rng.uniform(-155, -120), rng.uniform(-60, -30), rng.uniform(-110, -65)]
        lengths = [rng.randint(72, 92), rng.randint(61, 79), rng.randint(30, 43)]
        width = 18
    else:
        angles = [rng.uniform(-138, -105), rng.uniform(-83, -53)]
        lengths = [rng.randint(68, 87), rng.randint(52, 72)]
        width = 14
    x, y = base_x, base_y
    points = [(x, y)]
    for angle, length in zip(angles, lengths):
        radians = math.radians(angle)
        x += math.cos(radians) * length * scale
        y += math.sin(radians) * length * scale
        points.append((int(x), int(y)))
    for start, end in zip(points, points[1:]):
        draw.line((start, end), fill=color, width=width, joint="curve")
        for px, py in (start, end):
            radius = joint_radius if category == 1 else max(7, joint_radius-2)
            draw.ellipse((px-radius, py-radius, px+radius, py+radius),
                         fill="#344c4a", outline=color, width=3)
    if category == 1:
        tip_x, tip_y = points[-1]
        draw.line((tip_x, tip_y, tip_x+17, tip_y-6), fill="#d2e0d9", width=5)
        draw.line((tip_x+17, tip_y-6, tip_x+24, tip_y-13), fill="#d2e0d9", width=3)
        draw.line((tip_x+17, tip_y-6, tip_x+26, tip_y-2), fill="#d2e0d9", width=3)
    else:
        tip_x, tip_y = points[-1]
        draw.arc((tip_x-9, tip_y-9, tip_x+10, tip_y+10), 190, 340, fill="#e7efea", width=3)


def create_fixture() -> None:
    IMAGE_DIR.mkdir(parents=True, exist_ok=True)
    images, annotations = [], []
    annotation_id = 1
    for index in range(32):
        category_id = index % len(CLASSES) + 1
        rng = random.Random(index + 44)
        background = rng.choice(["#18282c", "#1c2e31", "#203236", "#192a2f"])
        image = Image.new("RGB", (480, 320), background)
        draw = ImageDraw.Draw(image)
        for x in range(24, 480, 32):
            draw.line((x, 0, x, 320), fill="#263a3d", width=1)
        for y in range(20, 320, 32):
            draw.line((0, y, 480, y), fill="#263a3d", width=1)
        draw_robot(draw, category_id, index + 302)
        file_name = f"fixture_{index+1:03d}.jpg"
        image.save(IMAGE_DIR / file_name, quality=94)
        images.append({"id": index + 1, "file_name": file_name, "width": 480, "height": 320,
                       "source_page": "Synthetic local quickstart fixture",
                       "license_url": "", "author": "setup_demo.py",
                       "credit": "Generated vector-style sample; not a factory photo",
                       "license": 0, "license_name": "synthetic"})
        annotations.append({"id": annotation_id, "image_id": index + 1,
                            "category_id": category_id, "bbox": [85, 45, 310, 240],
                            "area": 310 * 240, "iscrowd": 0, "score": 1.0,
                            "segmentation": []})
        annotation_id += 1
    coco = {"info": {"description": "Synthetic quickstart fixture only"},
            "images": images, "annotations": annotations,
            "categories": [{"id": index + 1, "name": name, "supercategory": "object"}
                           for index, name in enumerate(CLASSES)]}
    ANNOTATIONS.write_text(json.dumps(coco, indent=2), encoding="utf-8")
    command = [sys.executable, "train.py", "--annotations", str(ANNOTATIONS),
               "--images", str(IMAGE_DIR), "--epochs", "5", "--batch-size", "8",
               "--seed", "42", "--output", str(TRAINING)]
    subprocess.run(command, cwd=ROOT, check=True)
    print(f"Created synthetic quickstart fixture at: {FIXTURE}")
    print("The fixture is only for exercising the UI/API; it does not measure real-world model quality.")


if __name__ == "__main__":
    create_fixture()
