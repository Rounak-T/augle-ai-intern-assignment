# Candidate model update procedure

## Collect reviewed examples

Only an operator-confirmed category correction enters the feedback set. Keep the source image unchanged after review; the image fingerprint is checked before fine-tuning. A correction from a held-out validation image is used only for evaluation and must never be included in training.

## Fine-tune a candidate

When the configured number of reviewed examples and distinct source images is reached, copy the current champion weights and fine-tune that candidate at a low learning rate. Mix corrected examples with the original training examples to reduce forgetting. Do not modify the champion checkpoint during candidate training.

## Promotion and rollback

Compare the candidate and current champion on the same frozen, image-level holdout. Check overall accuracy, class recall, macro recall, and validation loss. Promote only when the candidate meets the configured gates; otherwise retain the current champion. Keep versioned checkpoints so an operator can restore a previous version.

## Evaluation limitation

The assignment dataset contains OWL-ViT-generated labels. Unless a validation example has been independently reviewed, its score is measured against those generated labels and is not a reliable estimate of factory performance. Use a sufficiently large, human-verified plant holdout before any production promotion.
