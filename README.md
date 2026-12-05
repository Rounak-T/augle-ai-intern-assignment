## Objective

This repository contains an end-to-end prototype for image collection, zero-shot annotation, COCO data handling, custom PyTorch training, and dataset auditing. It follows the three phases and deliverables in the assignment brief.

## Phase 1: Automated Collection & Zero-Shot Annotation

### Browser Automation

`collect_and_annotate.py` uses Playwright to visit Wikimedia Commons galleries and collect file-page links. It resolves those links to Commons image previews and records per-file source, author, and license metadata in `data/provenance.json`.

### Auto-Labeling Pipeline

The script uses the open-source `google/owlvit-base-patch32` zero-shot object detection model through Hugging Face Transformers. Candidate labels and the score threshold are command-line options. The generated boxes are model predictions and need human review before being treated as ground truth.

### Dataset Structuring

Images shorter than 640 pixels on their longest edge are rejected by default. Annotations are written in COCO-style JSON with `images`, `annotations`, and `categories`; the image records include source/license attribution when Commons provides it. The validator checks references, unique IDs, file presence, dimensions, license IDs, and bounding-box bounds. The original run produced 150 low-resolution images and 41 annotations. A refreshed run produced 127 high-resolution images and 190 annotations.

### Preprocessing

`dataset.py` reads the COCO annotations, loads images with Pillow, then uses OpenCV for crop extraction, resizing, RGB conversion, and normalization. Training augmentation applies horizontal flips and affine rotations to both pixels and bounding-box corners. The submitted annotations contain bounding boxes; segmentation masks are not generated.

## Phase 2: Custom PyTorch Training & Tracking

### Custom DataLoader

`CocoObjectDataset` is a PyTorch `Dataset` implemented in this repository. It parses the COCO JSON and yields normalized image crops with category labels.

### Model Architecture

`SmallResidualCNN` is custom and does not use a pretrained backbone. It contains three convolution blocks with two 3×3 convolutions, batch normalization, GELU activations, 1×1 skip projections, and max pooling, followed by global average pooling and a classification head. The README describes the actual task: classification of annotated crops, not full object detection.

### Custom Training Loop

`train.py` implements the training and validation loop directly. It uses the custom focal loss, AdamW, gradient clipping, `ReduceLROnPlateau`, early stopping, CPU/CUDA selection, and a reproducible seed. Samples from the same source image stay together in either the training or validation split.

### Experiment Tracking

TensorBoard records training and validation loss, accuracy, and learning rate. Augmented training samples are logged at every epoch. The checkpoint and metrics file are written under `outputs/`.

## Phase 3: Agentic RAG Data Auditor

### Auditor Context & Ingestion

`llm_auditor.py` reads the COCO annotations and, when present, `outputs/metrics.json`. Each image record (including empty detections), a category-distribution summary, and metric record becomes a retrieval document. A local TF-IDF sparse vector index is saved to `outputs/auditor_index.joblib` and reused when its documents match the current inputs; this is a lightweight lexical index rather than a dense semantic vector database. Query expansion and a relevance check keep box questions focused on annotated images and class questions grounded in the category summary.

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

Options 1–3 show the local dataset, training results, and an offline retrieval/Python-tool walkthrough. Option 4 runs the two live Gemini function-calling scenarios and uses API quota. It reads `GEMINI_API_KEY` from the root `.env` file each time it starts. If a key runs out of quota, replace the value in `.env`, save the file, then choose option 4 again. `.env` is excluded from Git; never commit it or share its contents.

## Run the Pipeline

Supply gallery pages whose terms allow reuse. This command collects from the four Wikimedia Commons categories used for the recorded run:

```powershell
python collect_and_annotate.py --url "https://commons.wikimedia.org/wiki/Category:Industrial_robots" "https://commons.wikimedia.org/wiki/Category:Robot_arms" "https://commons.wikimedia.org/wiki/Category:Robotic_arms" "https://commons.wikimedia.org/wiki/Category:Welding_robots" --limit 150 --min-dimension 640 --images outputs/highres_images --annotations outputs/highres_data --labels "industrial robotic arm" "robotic arm"
```

The observed refresh downloaded 127 qualifying images and generated 190 annotations.

Train the model on the high-resolution run and launch TensorBoard:

```powershell
python train.py --annotations outputs/highres_data/annotations.json --images outputs/highres_images --epochs 3 --output outputs/highres_training
tensorboard --logdir outputs/highres_training/tensorboard
```

Run the two local auditor scenarios:

```powershell
python llm_auditor.py --annotations outputs/highres_data/annotations.json --metrics outputs/highres_training/metrics.json --index outputs/highres_training/auditor_index.joblib --demo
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

The original 2026-12-03 run produced 150 low-resolution images. A high-resolution refresh on 2026-12-05 produced 127 images, all at least 640 pixels on the longest edge, with source pages and 11 license records. This is an improvement, but it does **not** meet the assignment's requirement for at least 150 high-resolution images. The training and auditor results below use this 127-image high-resolution subset.

### Training Run

Device: CPU. Seed: 42. Custom focal loss. Three epochs on 190 pseudo-labeled crops from the high-resolution subset. The best validation loss was **0.1744** at epoch 1; validation accuracy was **0.578**.

```text
epoch 1: train_loss=0.2620, val_loss=0.1744, val_accuracy=0.578
epoch 2: train_loss=0.2025, val_loss=0.1854, val_accuracy=0.578
epoch 3: train_loss=0.1980, val_loss=0.1998, val_accuracy=0.578
```

### Auditor Run

```text
images: 127
annotations: 190
category counts: industrial robotic arm=114, robotic arm=76
imbalance ratio: 1.50:1
mean bounding-box area: 44.83% of image area
suspicious small annotation entries (<0.1% of image area): 0
annotation entries below 20% of image area: 48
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
