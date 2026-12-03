## Objective

This repository contains an end-to-end prototype for image collection, zero-shot annotation, COCO data handling, custom PyTorch training, and dataset auditing. It follows the three phases and deliverables in the assignment brief.

## Phase 1: Automated Collection & Zero-Shot Annotation

### Browser Automation

`collect_and_annotate.py` uses Playwright to visit one or more image gallery pages. It downloads distinct visible image URLs until it reaches the requested limit or exhausts the supplied pages.

### Auto-Labeling Pipeline

The script uses the open-source `google/owlvit-base-patch32` zero-shot object detection model through Hugging Face Transformers. Candidate labels and the score threshold are command-line options. The generated boxes are model predictions and need human review before being treated as ground truth.

### Dataset Structuring

Annotations are written to `data/annotations.json` in COCO-style JSON with `images`, `annotations`, and `categories`. The validator checks image/category references, unique IDs, file presence, dimensions, and bounding-box bounds. This run produced **150 image records and 41 boxes**. The remaining images had no box above the selected model threshold.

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

`llm_auditor.py` reads the COCO annotations and, when present, `outputs/metrics.json`. Each annotation and metric record becomes a retrieval document. A local TF-IDF sparse vector index supports retrieval; this is a lightweight local index rather than a persistent semantic vector database.

### Complex RAG Query Interface

The command-line interface accepts natural-language questions. Retrieved annotation or training records are included as evidence in the response. Without an API key, the auditor runs local retrieval and statistics and prints evidence without LLM-generated prose.

### Tool Calling / Function Calling

The custom Python `dataset_statistics` tool computes image and box counts, category distribution, class imbalance, normalized box areas, and suspiciously small boxes. The optional OpenAI Chat Completions integration exposes this tool to the model and returns its result before the model answers. The API-backed tool-call path is implemented but has **not** been run for this submission; the recorded demo below is the offline Python-tool run, not proof of model-initiated calls.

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

## Run the Pipeline

Supply gallery pages whose terms allow reuse. This command collects from the four Wikimedia Commons categories used for the recorded run:

```powershell
python collect_and_annotate.py --url "https://commons.wikimedia.org/wiki/Category:Industrial_robots" "https://commons.wikimedia.org/wiki/Category:Robot_arms" "https://commons.wikimedia.org/wiki/Category:Robotic_arms" "https://commons.wikimedia.org/wiki/Category:Welding_robots" --limit 150 --labels "industrial robotic arm" "robotic arm"
```

Train the model and launch TensorBoard:

```powershell
python train.py --annotations data/annotations.json --images data/images --epochs 3
tensorboard --logdir outputs/tensorboard
```

Run the two local auditor scenarios:

```powershell
python llm_auditor.py --annotations data/annotations.json --metrics outputs/metrics.json --demo
```

To run the model-backed tool-call demo, first set `OPENAI_API_KEY` in the environment, then run:

```powershell
$env:OPENAI_API_KEY = "your-key"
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

Observed run on 2026-12-03. The source pages were the four Wikimedia Commons categories listed above. The collector saved 150 image records. At least one collected file was only 120 × 159 pixels; therefore, this run does **not** establish that all images meet the assignment's high-resolution requirement. Review source rights and image dimensions before redistribution.

### Training Run

Device: CPU. Seed: 42. Custom focal loss. Three epochs. The best validation loss was **0.1933** at epoch 1; validation accuracy was **0.333**.

```text
epoch 1: train_loss=0.2388, val_loss=0.1933, val_accuracy=0.333
epoch 2: train_loss=0.4424, val_loss=0.2411, val_accuracy=0.333
epoch 3: train_loss=0.3223, val_loss=0.2280, val_accuracy=0.333
```

### Auditor Run

```text
images: 150
annotations: 41
category counts: industrial robotic arm=27, robotic arm=14
imbalance ratio: 1.93:1
suspicious small boxes (<0.1% of image area): 0
```

These are observed baseline results on pseudo-labels, not a claim of strong model performance. The offline auditor scenarios ran successfully. The API-backed LLM function-call demo remains unverified until run with a valid API key; do not describe the offline output as an LLM tool-call trace.