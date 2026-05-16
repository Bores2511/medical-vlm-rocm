# Dataset Preparation

This document describes how to construct the manifest files referenced by the
training configurations.

## MIMIC-CXR

1. Obtain credentialed access at https://physionet.org/content/mimic-cxr-jpg/2.0.0/
2. Download `mimic-cxr-jpg` and `mimic-cxr-reports` to your data root.
3. Run:

```bash
python scripts/build_mimic_manifest.py \
    --jpg-root  /datasets/mimic-cxr-jpg/files \
    --report-root /datasets/mimic-cxr-reports/files \
    --split train --out data/mimic_train.jsonl
```

The script extracts the `FINDINGS:` and `IMPRESSION:` sections via regex,
filters out studies with empty impression text, and selects the first frontal
view per study.

## IU X-Ray (Open-i)

Available without credentialing at https://openi.nlm.nih.gov/. Use
`medvlm.data.IUXRayDataset` directly on the provided CSV.
