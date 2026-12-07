## Objective

This repository contains an end-to-end prototype for image collection, zero-shot annotation, COCO data handling, custom PyTorch training, and dataset auditing. It follows the three phases and deliverables in the assignment brief.

## Phase 1: Automated Collection & Zero-Shot Annotation

### Browser Automation

`collect_and_annotate.py` uses Playwright to visit Wikimedia Commons galleries and collect file-page links. It resolves those links to Commons image previews and records per-file source, author, and license metadata in `data/provenance.json`.

### Auto-Labeling Pipeline

The script uses the open-source `google/owlvit-base-patch32` zero-shot object detection model through Hugging Face Transformers. Candidate labels and the score threshold are command-line options. The generated boxes are model predictions and need human review before being treated as ground truth.

### Dataset Structuring

Images shorter than 640 pixels on their longest edge are rejected by default. Annotations are written in COCO-style JSON with `images`, `annotations`, and `categories`; the image records include source/license attribution when Commons provides it. The validator checks references, unique IDs, file presence, dimensions, license IDs, and bounding-box bounds. The combined high-resolution run has 160 images and 226 model-proposed boxes across three labels. The `robot gripper` category uses alternate OWL-ViT phrases mapped to one canonical COCO label; overlapping boxes are suppressed.

### Preprocessing

`dataset.py` reads the COCO annotations, loads images with Pillow, then uses OpenCV for crop extraction, resizing, RGB conversion, and normalization. Training augmentation applies horizontal flips and affine rotations to both pixels and bounding-box corners. The submitted annotations contain bounding boxes; segmentation masks are not generated.

## Phase 2: Custom PyTorch Training & Tracking

### Custom DataLoader

`CocoObjectDataset` is a PyTorch `Dataset` implemented in this repository. It parses the COCO JSON and yields normalized image crops with category labels.

### Model Architecture

`SmallResidualCNN` is custom and does not use a pretrained backbone. It contains three convolution blocks with two 3×3 convolutions, batch normalization, GELU activations, 1×1 skip projections, and max pooling, followed by global average pooling and a classification head. The README describes the actual task: classification of annotated crops, not full object detection.

### Custom Training Loop

`train.py` implements the training and validation loop directly. It uses the custom focal loss, AdamW, gradient clipping, `ReduceLROnPlateau`, early stopping, CPU/CUDA selection, and a reproducible seed. Samples from the same source image stay together in either the training or validation split.

### Operator Feedback and Guarded Model Updates

`feedback_learning.py` and `api.py` add a human-in-the-loop update cycle for the crop classifier. The browser queues training and validation crops from lowest confidence first and records each operator correction with the source annotation/image, image SHA-256, reviewer, confidence, and model version. The image-level holdout is frozen in the model registry; its independently reviewed labels are evaluation-only and never enter training.

Once there are at least 12 new training corrections across 8 training images, plus 12 human-verified holdout crops across 6 images with at least 2 examples per class, the system automatically fine-tunes a **candidate copy** of the champion at a low learning rate. It mixes corrected and original training examples, giving reviewed examples 2.5× sampling weight, and stops early if the human-verified holdout loss stops improving. Promotion requires no accuracy regression, no more than a 0.05 recall drop per class or macro recall, and no more than a 0.01 validation-loss increase. Otherwise, the existing champion remains active. Versioned checkpoints and an atomic champion manifest support rollback. These are conservative prototype gates, not a claim of production validation.

### Experiment Tracking

TensorBoard records training and validation loss, accuracy, and learning rate. Augmented training samples are logged at every epoch. The checkpoint and metrics file are written under `outputs/`.

## Phase 3: Agentic RAG Data Auditor

### Auditor Context & Ingestion

`llm_auditor.py` keeps the assignment’s COCO/metrics auditor. `rag_service.py` powers the browser assistant: it retrieves chunks from operator procedures, COCO provenance and boxes, training metrics, and recorded inspection runs. It returns source citations and can run deterministic Python tools for inspection lookup, inspection summaries, and COCO statistics. Optional Gemini synthesis is off by default; it receives the retrieved evidence and tool results and uses the `GEMINI_API_KEY` from `.env` when enabled.

### Complex RAG Query Interface

The command-line interface accepts natural-language questions. Retrieved annotation or training records are included as evidence in the response. Without an API key, the auditor runs local retrieval and statistics and prints evidence without LLM-generated prose.

### Tool Calling / Function Calling

The custom Python `dataset_statistics` tool computes image and box counts, category distribution, class imbalance, normalized box areas, and suspiciously small boxes. The Gemini API integration exposes this Python function to the model, executes the returned function call locally, and sends the result back for its final answer. A live two-scenario Gemini tool-call run is recorded below. The offline demo runs local retrieval and statistics without making API calls.

## Setup Guide

Use **Python 3.12**. From PowerShell in the repository root:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m playwright install chromium
```

For GPU training, install the PyTorch build appropriate for the machine, then keep the remaining dependencies at the pinned versions in `requirements.txt`.

## Terminal Demo

Launch the interactive menu from the repository root:

```powershell
python demo.py
```

Options 1–4 show the local dataset, training results, and auditor demos. Option 5 opens a human review queue and automatically attempts a guarded model update when its training and human-verified evaluation thresholds are met. Option 6 shows the champion and feedback status. For a browser interface, use the section below.

## Browser Workcell Demo

Start the FastAPI app from PowerShell:

```powershell
python start_demo.py
```

Open `http://127.0.0.1:8000`. If the ignored high-resolution images and checkpoint exist locally, the app uses them. In a fresh clone, it creates a small synthetic quickstart fixture and trains a small model so the interface can be explored without a data download or API key. That fixture is explicitly synthetic; it is not an industrial performance result. API documentation is at `http://127.0.0.1:8000/docs`.

The browser flow lets an operator select a COCO object crop or upload an image and draw a crop, run the active CNN, review evidence and confidence, and submit a corrected category. Low-confidence predictions are marked `REVIEW`; confident predictions are `CLASSIFIED`. Feedback and status history are recorded in local SQLite. Corrected uploads are added to a supplemental COCO file after operator confirmation. No endpoint actuates a PLC or robot. The server binds to `127.0.0.1` by default and is intended for local demonstration, not shared deployment.

The operations assistant retrieves procedures, provenance, inspection records, and metrics with citations. The Python statistics and inspection tools work without an LLM. The Gemini checkbox is optional and makes an API request only when selected.

## Operator Feedback Model Update

Run the interactive review flow directly from the terminal, or use browser option 5:

```powershell
python feedback_learning.py review
```

The crop opens in your image viewer. Inspect it, then enter its corrected category ID, `S` to skip, or `Q` to finish. Training corrections and validation-only labels are marked separately. Promotion waits for at least 12 new training corrections across 8 images and 12 human-verified validation crops across 6 images, with at least 2 validation examples per class. To check the active model and queued feedback:

```powershell
python feedback_learning.py status
```

To make a prediction with the currently promoted model, provide an image and an `[x, y, width, height]` crop box:

```powershell
python feedback_learning.py predict --image path\to\image.jpg --bbox 100 80 320 240
```

If a new version causes problems, point the champion back to the preceding version:

```powershell
python feedback_learning.py rollback
```

Feedback is cumulative and candidate training starts from the current champion, retaining prior operator corrections while replaying the original training examples. A fixed image-level holdout is saved in the model registry so later dataset additions cannot move evaluation images into training. Candidate promotion is deliberately conservative; a rejected update leaves the current model active. Keep the original `best_model.pt`, model registry, and SQLite feedback database together for reproducible local use. Generated model and feedback artifacts are ignored by Git and are not uploaded by default.

## Tests

Run the small unit suite with:

```powershell
python -m unittest discover -s tests -v
```

## Run the Pipeline

Supply gallery pages whose terms allow reuse. This command collects from the four Wikimedia Commons categories used for the recorded run:

```powershell
python collect_and_annotate.py --url "https://commons.wikimedia.org/wiki/Category:Industrial_robots" "https://commons.wikimedia.org/wiki/Category:Robot_arms" "https://commons.wikimedia.org/wiki/Category:Robotic_arms" "https://commons.wikimedia.org/wiki/Category:Welding_robots" --limit 150 --min-dimension 640 --images outputs/highres_images --annotations outputs/highres_data --labels "industrial robotic arm" "robotic arm"
```

To add the third class to an existing 127-image run, collect and annotate the gripper-focused extension, then merge its unique images and boxes into the existing COCO file:

```powershell
python collect_and_annotate.py --url "https://commons.wikimedia.org/wiki/Category:Grippers" "https://commons.wikimedia.org/wiki/Category:End_effector" "https://commons.wikimedia.org/wiki/Category:Vacuum_grippers" "https://commons.wikimedia.org/wiki/Category:Robot_arms" --limit 35 --min-dimension 640 --images outputs/extension_images --annotations outputs/extension_data --labels "industrial robotic arm" "robotic arm" "robot gripper"
python merge_coco_datasets.py --extension-annotations outputs/extension_data/annotations.json --extension-images outputs/extension_images
```

The original 127-image high-resolution set was expanded with 33 unique images. The merged COCO file has 160 images and 226 pseudo-label boxes: `industrial robotic arm` 128, `robotic arm` 87, and `robot gripper` 11. The gripper boxes are model proposals and need operator review; they are not ground truth.

Train the model on the high-resolution run and launch TensorBoard:

```powershell
python train.py --annotations outputs/highres_data/annotations.json --images outputs/highres_images --epochs 3 --output outputs/highres_training_guarded
tensorboard --logdir outputs/highres_training_guarded/tensorboard
```

Run the two local auditor scenarios:

```powershell
python llm_auditor.py --annotations outputs/highres_data/annotations.json --metrics outputs/highres_training_guarded/metrics.json --index outputs/highres_training_guarded/auditor_index.joblib --demo
```

To run the Gemini model-backed tool-call demo, create a file named `.env` in the repository root and add your key on one line. The repository's `.gitignore` excludes `.env`; the script reads it automatically, and its value takes precedence over a terminal environment variable.

```text
GEMINI_API_KEY=paste-your-key-here
```

Then run:
```powershell
python llm_auditor.py --annotations data/annotations.json --metrics outputs/metrics.json --demo --llm
```

## Architecture Notes

- **Collection and annotation:** Playwright finds gallery images; Requests downloads them; OWL-ViT proposes bounding boxes for the configured labels.
- **COCO geometry:** Boxes use `[x, y, width, height]` and are clipped to image bounds. The validator checks the generated references and geometry before training.
- **Preprocessing:** OpenCV resizing, normalization, horizontal flips, and affine rotations are applied. The same affine transform is applied to bounding-box corners.
- **CNN design:** Residual skip projections preserve a short gradient path when channel widths change. Two 3×3 convolutions per block extract local features; global average pooling limits the classifier size for this small dataset.
- **Training choices:** Focal loss reduces the influence of easy examples. AdamW, gradient clipping, a validation-loss scheduler, early stopping, an image-level split, and a fixed seed support controlled training.
- **Auditor design:** TF-IDF retrieval is local and reproducible. Numerical dataset claims come from the Python statistics tool rather than being inferred from retrieved text alone.

## Sample Outputs

The original 2026-12-03 run produced 150 low-resolution images. The final high-resolution set has 160 images, all at least 640 pixels on the longest edge, with source pages and license records. It contains 226 model-proposed boxes across three classes. The training and auditor results below use this combined high-resolution set.

### Training Run

Device: CPU. Seed: 42. Custom focal loss. Three epochs on 226 pseudo-labeled crops across three labels. The best validation loss was **0.4365** at epoch 3; its validation accuracy was **0.442**. The image-level split reserves two distinct gripper images for validation. This small automatically-labelled dataset is a prototype check, not evidence of production inspection accuracy.

```text
epoch 1: train_loss=0.4634, val_loss=0.4390, val_accuracy=0.577
epoch 2: train_loss=0.3284, val_loss=0.4509, val_accuracy=0.346
epoch 3: train_loss=0.2950, val_loss=0.4365, val_accuracy=0.442
```

### Auditor Run

```text
images: 160
annotations: 226
category counts: industrial robotic arm=128, robotic arm=87, robot gripper=11
```

These are observed baseline results on pseudo-labels, not a claim of strong model performance. The offline auditor scenarios ran successfully. The live Gemini function-call results are documented below and should be described separately from the offline Python-only run.

### Gemini Function-Calling Demo

Live Gemini API run observed on 2026-12-05 against the original 150-image low-resolution COCO file. Both scenarios produced model-initiated `dataset_statistics` calls, which ran locally against that JSON:

```text
Scenario 1 — small boxes
Tool arguments: analysis=small_boxes, min_area_fraction=0.2
Result: image_0104.jpg, industrial robotic arm, area fraction=0.151042

Scenario 2 — class distribution
Tool arguments: analysis=class_distribution
Result: industrial robotic arm=27, robotic arm=14, imbalance ratio=1.9286
```

The observed first call selected a 20% area cutoff, and the tool returned the matching box. The current demo prompt explicitly asks for boxes below 20% of image area so the cutoff is visible and repeatable.
