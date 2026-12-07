from __future__ import annotations

import os
from pathlib import Path

import uvicorn


ROOT = Path(__file__).resolve().parent
REAL_ANNOTATIONS = ROOT / "outputs" / "highres_data" / "annotations.json"
REAL_IMAGES = ROOT / "outputs" / "highres_images"
REAL_TRAINING = ROOT / "outputs" / "highres_training_guarded"


def configure_demo_data() -> None:
    if REAL_ANNOTATIONS.is_file() and (REAL_TRAINING / "best_model.pt").is_file():
        os.environ["AUGLE_ANNOTATIONS"] = str(REAL_ANNOTATIONS)
        os.environ["AUGLE_IMAGE_DIR"] = str(REAL_IMAGES)
        os.environ["AUGLE_TRAINING_DIR"] = str(REAL_TRAINING)
        return
    from setup_demo import ANNOTATIONS, FIXTURE, IMAGE_DIR, TRAINING, create_fixture
    if not ANNOTATIONS.is_file() or not (TRAINING / "best_model.pt").is_file():
        print("No collected dataset/checkpoint found. Preparing a synthetic quickstart fixture…")
        create_fixture()
    os.environ["AUGLE_ANNOTATIONS"] = str(ANNOTATIONS)
    os.environ["AUGLE_IMAGE_DIR"] = str(IMAGE_DIR)
    os.environ["AUGLE_TRAINING_DIR"] = str(TRAINING)
    os.environ["AUGLE_HISTORY_DB"] = str(FIXTURE / "inspection_history.sqlite3")


def main() -> None:
    configure_demo_data()
    print("Opening Augle Workcell Intelligence at http://127.0.0.1:8000")
    print("Press Ctrl+C to stop. The prototype does not control a robot or PLC.")
    uvicorn.run("api:app", host="127.0.0.1", port=8000, reload=False)


if __name__ == "__main__":
    main()
