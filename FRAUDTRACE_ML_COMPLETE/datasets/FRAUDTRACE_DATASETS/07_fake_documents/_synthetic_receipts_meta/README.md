# FRAUDTRACE Synthetic Document Forgery Dataset

IMPORTANT: This is a procedurally generated SYNTHETIC dataset, not a real-world or independently sourced forensic benchmark.

## Contents
- 160 synthetic receipt-like document images (JPEG)
- 80 authentic / pristine examples
- 80 forged examples with a deliberately altered grand-total field
- Pixel masks: white (255) marks the edited total region; black (0) is unmarked
- labels.csv with image label, split, mask filename and forgery type
- train.txt, val.txt, test.txt split manifests

## Splits
- Train: 112 images
- Validation: 24 images
- Test: 24 images
The split is image-level. These are independently generated examples; no real receipt identities or private data are used.

## Intended use
Use for a smoke test, pipeline integration, baseline classifier, and segmentation plumbing only.
Do NOT report performance on this dataset as evidence of real-world document forgery detection. It contains a narrow, synthetic alteration pattern and may be easy to overfit.
For meaningful evaluation, obtain licensed real-world datasets such as Find it Again!, DocTamper, or the payslip forgery dataset from their respective owners.

## Label mapping
authentic -> pristine
forged -> forged

## Suggested baseline
Resize images consistently; train a small CNN classifier. For localization, train a segmentation model using the provided masks. Keep the supplied split manifests.
