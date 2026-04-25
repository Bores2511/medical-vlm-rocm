# medical-vlm-rocm

**A Vision–Language Model for Automated Radiology Report Generation, optimized for AMD ROCm Instinct accelerators.**

This repository accompanies an ongoing research investigation into multimodal medical AI, specifically the task of generating free-text radiological impressions from chest X-ray images. We adapt encoder–decoder vision–language architectures (CLIP-style image encoders coupled with autoregressive language decoders) to the constraints of the medical imaging domain, and we deliberately target the AMD ROCm software stack to assess the viability of Instinct-class accelerators (MI210 / MI250 / MI300) for clinical-grade multimodal training.

> **Status:** Active research preview. Pretrained adapter weights are not yet released; training and evaluation scripts are reproducible end-to-end on a MI250 single-node configuration.

---

## 1. Background

Automated radiology report generation has been studied extensively since the seminal work of Jing et al. (2018) and Chen et al. (2020). More recent vision–language models — including LLaVA-Med (Li et al., 2023), MedFlamingo (Moor et al., 2023), and CheXagent (Chen et al., 2024) — demonstrate that large-scale multimodal pretraining substantially improves clinical text fidelity, though concerns regarding hallucination, factual consistency with reference reports, and dataset bias remain open problems.

This work investigates three orthogonal directions:

1. **Modality fusion strategies** — early fusion via cross-attention vs. late fusion via projection layers, evaluated on the MIMIC-CXR corpus (Johnson et al., 2019).
2. **Curriculum-based training** — progressing from disease-classification pretraining (CheXpert; Irvin et al., 2019) to full report generation.
3. **Hardware portability** — reproducing established results on the AMD ROCm software stack, with throughput and convergence comparisons against published CUDA baselines.

---

## 2. Methodology

The model consists of three principal components:

- **Vision Encoder** — a ViT-B/16 backbone, optionally initialized from BiomedCLIP (Zhang et al., 2023).
- **Cross-Modal Projector** — a two-layer MLP that maps visual tokens into the language model embedding space.
- **Language Decoder** — an autoregressive transformer (default: `microsoft/BioGPT-Large` or `meta-llama/Llama-3.2-1B`) generating the *Findings* and *Impression* sections.

Training proceeds in two stages following the LLaVA paradigm: (i) projector pretraining with frozen encoder and decoder, (ii) end-to-end instruction fine-tuning with LoRA adapters on the language decoder. See `docs/architecture.md` for the formal specification.

---

## 3. Repository Structure

```
medvlm/                 # Core package
├── models/             # Encoders, decoders, projectors
├── data/               # MIMIC-CXR / IU-X-Ray dataset adapters
└── utils/              # Logging, metric implementations, ROCm helpers
train/                  # Training entry points
eval/                   # Evaluation scripts (BLEU, ROUGE, CIDEr, RadGraph-F1)
configs/                # YAML configuration files
docs/                   # Architecture notes, dataset preparation
```

---

## 4. Why AMD ROCm Instinct GPUs

The choice of the AMD ROCm software stack and Instinct-class accelerators is motivated by both scientific and pragmatic considerations.

From a *scientific* standpoint, the reproducibility of multimodal medical AI on heterogeneous hardware platforms is an under-reported aspect of the literature. The overwhelming majority of recently published vision–language medical models report results on NVIDIA A100 / H100 hardware exclusively. Establishing whether equivalent convergence behaviour, throughput, and final task quality can be achieved on AMD MI250 / MI300 is a non-trivial contribution to the community, particularly given recent advances in the ROCm port of `flash-attention`, `bitsandbytes`, and `xformers`.

From a *pragmatic* standpoint, the high HBM capacity (128 GB on MI250, 192 GB on MI300X) of Instinct accelerators is well-matched to the activation footprint of high-resolution medical imagery (typically 384×384 or 512×512 chest radiographs) combined with long-context language decoders. The MI300X in particular enables single-GPU training of decoder models up to ~7B parameters without tensor-parallel sharding — a configuration we exploit in `configs/mi300x_single_gpu.yaml`. Furthermore, the open nature of the ROCm stack aligns with the project's commitment to fully reproducible clinical AI research.

---

## 5. Quickstart

```bash
# 1. Environment
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 2. Verify ROCm visibility
python -c "import torch; print(torch.cuda.is_available(), torch.version.hip)"

# 3. Train (single MI250 node)
accelerate launch train/train_vlm.py --config configs/mi250_base.yaml

# 4. Evaluate
python eval/run_eval.py --checkpoint outputs/ckpt-best --split test
```

---

## 6. Datasets

| Dataset       | Modality        | Size       | License                              |
|---------------|-----------------|------------|--------------------------------------|
| MIMIC-CXR     | Chest X-ray + report | 377k studies | PhysioNet Credentialed Health Data License 1.5.0 |
| IU X-Ray      | Chest X-ray + report | 7.4k studies | Open Access                          |
| CheXpert      | Chest X-ray (labels) | 224k studies | Stanford ML Group License            |

This repository does not redistribute any patient data. Researchers must independently obtain credentialed access through PhysioNet.

---

## 7. References

1. Chen, Z., et al. (2020). *Generating Radiology Reports via Memory-driven Transformer.* EMNLP.
2. Chen, Z., et al. (2024). *CheXagent: Towards a Foundation Model for Chest X-ray Interpretation.* arXiv:2401.12208.
3. Irvin, J., et al. (2019). *CheXpert: A Large Chest Radiograph Dataset with Uncertainty Labels.* AAAI.
4. Jing, B., Xie, P., Xing, E. (2018). *On the Automatic Generation of Medical Imaging Reports.* ACL.
5. Johnson, A. E. W., et al. (2019). *MIMIC-CXR, a de-identified publicly available database of chest radiographs.* Scientific Data 6.
6. Li, C., et al. (2023). *LLaVA-Med: Training a Large Language-and-Vision Assistant for Biomedicine.* NeurIPS.
7. Moor, M., et al. (2023). *Med-Flamingo: a Multimodal Medical Few-shot Learner.* ML4H.
8. Zhang, S., et al. (2023). *BiomedCLIP: a multimodal biomedical foundation model.* arXiv:2303.00915.

---

## 8. Citation

If you use this codebase or its derivative artefacts in academic work, please cite:

```bibtex
@misc{rizal2026medvlmrocm,
  author       = {Rizal, Fah},
  title        = {medical-vlm-rocm: A Reproducible Vision-Language Pipeline for
                  Radiology Report Generation on AMD ROCm},
  year         = {2026},
  howpublished = {\url{https://github.com/Bores2511/medical-vlm-rocm}},
  note         = {Research preview}
}
```

---

## 9. License

Code is released under the **Apache License 2.0** (see `LICENSE`). Model weights, when released, will be distributed under a separate research-only license consistent with the source dataset terms.
