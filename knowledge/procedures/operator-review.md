# Demo inspection review procedure

## Before reviewing a crop

Confirm that the image shows the intended object and that the selected box contains the whole visible object. Check that the image is not blurred, obstructed, or unusually dark. If the crop does not support a clear label, leave it for another reviewer rather than guessing.

## Correcting a model result

Compare the crop with the available dataset categories. Select the category that best matches the visible crop, then add a short note when the image is ambiguous. The correction is stored with the image fingerprint, model version, reviewer, and time so the team can trace how the label was produced.

## Uncertain cases

Low-confidence predictions are marked REVIEW. A reviewer should verify the crop and correct the label before it is used as a training example. Confidence is a model score, not a guarantee that the prediction is correct.

## Scope of this demonstration

This prototype classifies user-selected object crops as robot-arm image categories. It does not determine whether a real machine is safe, detect manufacturing defects, or control a robot or PLC. Production use requires validated procedures, representative plant data, access controls, and safety review.
