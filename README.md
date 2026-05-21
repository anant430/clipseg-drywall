# clipseg-drywall

**Model:** CLIPSeg rd64-refined | **Seed:** 42 | **Hardware:** Kaggle T4 16 GB

> **Weights:** Hosted on Kaggle — [anantsingh430/clipseg-based-semantic-segmentation](https://www.kaggle.com/datasets/anantsingh430/clipseg-based-semantic-segmentation) (603.2 MB, public)

---

## Quick Summary

This repository fine-tunes **CLIPSeg** (CIDAS/clipseg-rd64-refined, Lüddecke & Ecker CVPR 2022) for binary text-conditioned segmentation of two drywall defect classes: taping/joint areas and surface cracks. A single model handles both tasks — the defect class is selected entirely via natural-language prompt at inference time, with no architectural switching. The final combined test mIoU is **0.5181** (taping: 0.6662, cracks: 0.3700) with cross-prompt consistency above 0.983 for both tasks.

---

## Results at a Glance

| Task | mIoU | Dice | Threshold |
|---|---|---|---|
| Taping | 0.6662 | 0.7905 | 0.65 |
| Cracks | 0.3700 | 0.5150 | 0.50 |
| **Combined** | **0.5181** | — | — |

**Cross-prompt consistency:** Taping = 0.9837 | Cracks = 0.9841

---

## Repo Structure

```
clipseg-drywall.ipynb          # Full pipeline (install → train → eval → masks)
REPORT.md                      # Detailed methodology, results, failure analysis
ARCHITECTURE.md                # Model design, loss functions, data pipeline
README.md                      # This file
prediction_masks/
├── taping/                    # 179 PNG masks (single-channel, values {0,255})
└── cracks/                    # 806 PNG masks
report_visuals/
├── training_curves.png
├── taping_qualitative.png     # 4-sample qualitative grid
└── cracks_qualitative.png     # 4-sample qualitative grid
```

> **Note:** Model weights (`best_clipseg_v5_seed42.pt`, 603.2 MB) are not stored in this repo.
> Download from Kaggle: [anantsingh430/clipseg-based-semantic-segmentation](https://www.kaggle.com/datasets/anantsingh430/clipseg-based-semantic-segmentation)

---

## How to Reproduce

### 1. Install dependencies (Cell 1)

```bash
pip install transformers==4.40.0 roboflow albumentations==1.3.1 tqdm \
            opencv-python-headless scikit-image
```

### 2. Set your Roboflow API key

Replace the hardcoded key in Cell 4 with your own, or load from environment:

```python
import os
ROBOFLOW_API_KEY = os.environ["ROBOFLOW_API_KEY"]
```

### 3. Run all cells top-to-bottom

The notebook is self-contained. Cells execute in order:

| Cell | Action |
|---|---|
| 1 | Install packages |
| 2 | Imports + reproducibility seeds |
| 3 | Config (CFG dict) + prompts |
| 4 | Download datasets from Roboflow |
| 5 | COCO mask loader + YOLO-seg fallback |
| 6 | Augmentation pipeline + PyTorch Dataset |
| 7 | Loss functions (FocalTversky + SoftClDice) |
| 8 | Metric functions + threshold search |
| 9 | Model + data loaders (70/15/15 re-split) |
| 10 | Training loop definition |
| 11 | Run training (148.8 min on T4) |
| 12 | Plot training curves |
| 13 | Threshold search + test evaluation |
| 14 | TTA + post-processing + mask generation |
| 15 | Qualitative visualisation (5-panel grid) |
| 16 | Per-prompt evaluation + consistency |
| 17 | Inference timing |
| 18 | Auto-generate README.md |
| 19 | Bug-fix verification checklist |
| 20 | Create submission.zip |

### 4. Outputs

After running, the following are created automatically:

- `prediction_masks/taping/` — 179 PNG masks
- `prediction_masks/cracks/` — 806 PNG masks
- `report_visuals/training_curves.png`
- `report_visuals/taping_qualitative.png`
- `report_visuals/cracks_qualitative.png`

The model checkpoint (`best_clipseg_v5_seed42.pt`) is saved during training but hosted separately on Kaggle — see link above.

---

## Key Design Decisions

**1. Why CLIPSeg?**
Text-prompt driven segmentation means both defect classes share one model with no task-specific heads. CLIP's pretraining on 400M image-text pairs gives the model semantic priors for construction/defect vocabulary out of the box, reducing the data required for fine-tuning.

**2. Why PEFT with 300:1 LR ratio?**
The CLIP backbone encodes rich visual-language representations built from 400M training pairs. Training it at the same LR as the decoder would destroy these representations within a few epochs on a dataset of this scale (~1,000–4,000 images) (catastrophic forgetting). The 300:1 differential (`lr_backbone=1e-6`, `lr_decoder=3e-4`) allows decoder specialisation while the backbone drifts imperceptibly.

**3. Why task-specific loss (FocalTversky + clDice for cracks only)?**
clDice trains on the skeleton/centerline of the predicted mask, preserving topological connectivity for thin linear structures. This is essential for cracks (thin, branching paths). Applying clDice to taping would train the model to predict a thin centerline through wide blob regions, collapsing IoU. Taping uses FocalTversky-only with a more balanced α/β (0.4/0.6) since regions are large and class imbalance is less severe.

**4. Why threshold clamping?**
The validation-optimal crack threshold (0.94) was derived from the val split. Applying 0.94 to test images would produce near-empty masks due to the distribution shift between val and test. Clamping to 0.50 (crack) and 0.65 (taping) trades a small amount of val-measured mIoU for better generalisation to unseen data.

**5. Why 5-prompt ensemble + TTA?**
Prompt variance (e.g., "segment crack" vs "detect crack") introduces small but non-zero prediction variance. Averaging 5 prompt probability maps before thresholding reduces this variance. 3-flip TTA (original + hflip + vflip) smooths spatial prediction noise at boundaries. Combined: 15 forward passes per image for more stable masks.

---

## Hardware & Runtime

| Metric | Value |
|---|---|
| Weights | [Kaggle Dataset](https://www.kaggle.com/datasets/anantsingh430/clipseg-based-semantic-segmentation) (603.2 MB, public) |
| Hardware | Kaggle T4 GPU (16 GB VRAM) |
| Total training time | 148.8 minutes |
| Best epoch | 84 |
| Checkpoint size | 603.2 MB |
| Total parameters | 150.7M |
| Full ensemble inference | ~7.96 s/image (15 forward passes) |
| Single 3-flip TTA inference | 113.5 ms/image |
| Peak GPU memory | ~12–14 GB (float16, batch=8) |

---

## Seeds & Reproducibility

All randomness is fixed with `seed=42`:

```python
import os, random
import numpy as np
import torch

SEED = 42
os.environ["PYTHONHASHSEED"] = str(SEED)
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark     = False
```

Data splits use `random.Random(42).shuffle()` (Cell 9) to ensure the same 70/15/15 split every run. Qualitative sample selection uses `random.Random(42).sample()` (Cell 15).
