# Drywall QA — Text-Prompted Binary Segmentation

## Approach
Fine-tuned **CLIPSeg rd64-refined** (CIDAS/clipseg-rd64-refined, Lüddecke & Ecker CVPR 2022)
for binary text-conditioned segmentation of drywall defects.
Text prompts are injected via **FiLM** (Feature-wise Linear Modulation) at every decoder layer
using CLIP's frozen text encoder. Five prompt variants per class are used during training
and averaged at inference for cross-prompt stability.

**Key design decisions:**
- Task-specific `CompoundLoss`: `clDice` applied to cracks only (not taping — wide regions
  would collapse to a centerline under skeleton loss)
- Masked-index loss routing: each sample routed to its task loss based on prompt text
- CLAHE augmentation (p=0.5) improves crack visibility; `ElasticTransform` removed
  (alpha=120 broke thin-crack topology by misaligning mask and image)
- Per-task threshold search on validation set (range 0.05–0.95); crack threshold
  is typically 0.10–0.35 for 2–8% foreground density
- Differential LR: decoder `3e-4`, backbone `1e-6` (300:1 prevents CLIP forgetting)

## Model
| Property | Value |
|---|---|
| Architecture | CLIPSeg rd64-refined |
| Total parameters | 150.7M |
| Backbone | CLIP ViT-B/16 (frozen, lr=1e-6) |
| Trainable params | ~1.1M (decoder) |
| Loss (cracks) | FocalTversky(α=0.1,β=0.9)×0.6 + clDice×0.4 |
| Loss (taping) | FocalTversky(α=0.4,β=0.6)×1.0 |
| Augmentation | CLAHE→HFlip→VFlip→Rotate90→GridDistortion(safe) |
| Seed | 42 |

## Data Splits
| Split | Taping | Cracks |
|---|---|---|
| Train | 830 | 3758 |
| Val   | 177   | 805   |
| Test  | 179  | 806  |

## Results
| Prompt | mIoU | Dice |
|---|---|---|
| segment taping area | 0.6662 | 0.7905 |
| segment crack       | 0.3700 | 0.5150 |
| **Combined**        | **0.5181** | **0.6527** |

### Per-Prompt Breakdown (Cracks)
| Prompt | mIoU | Dice |
|---|---|---|
| segment crack | 0.3722 | 0.5170 |
| segment wall crack | 0.3712 | 0.5162 |
| segment fracture | 0.3704 | 0.5155 |
| highlight crack | 0.3748 | 0.5196 |
| detect crack | 0.3718 | 0.5167 |

### Per-Prompt Breakdown (Taping)
| Prompt | mIoU | Dice |
|---|---|---|
| segment taping area | 0.6644 | 0.7892 |
| segment joint tape | 0.6644 | 0.7892 |
| segment drywall seam | 0.6640 | 0.7890 |
| segment wall joint | 0.6647 | 0.7895 |
| highlight taping region | 0.6639 | 0.7889 |

### Cross-Prompt Consistency
| Task | Agreement Score |
|---|---|
| Taping | 0.9837 |
| Cracks | 0.9841 |

## Runtime & Footprint
| Metric | Value |
|---|---|
| Training time | 148.8 min |
| Best epoch | 84 |
| Avg inference (3-flip TTA) | 113.5 ms/image |
| Checkpoint size | 603.2 MB |
| GPU | T4 16 GB (fp16 AMP) |

## Optimal Thresholds
| Task | Threshold |
|---|---|
| Taping | 0.65 |
| Cracks | 0.50 |

## Failure Modes
- **Hairline cracks < 2px wide**: insufficient resolution at 352×352 for very fine cracks
- **Taping behind tape + texture overlap**: FP when drywall texture resembles joint color
- **Dark/low-contrast images**: CLAHE mitigates but severe cases still challenging
- **Ambiguous prompts**: 'segment defect' routes to crack head (keyword fallback)

## Reproducibility
```bash
# Install
pip install transformers==4.40.0 roboflow albumentations==1.3.1 tqdm opencv-python-headless
# Run
# Set ROBOFLOW_API_KEY in Cell 4, then Run All
```
```python
SEED = 42  # set in Cell 2
```

## Visual Examples
See `report_visuals/taping_qualitative.png` and `report_visuals/cracks_qualitative.png`
(5-panel: Original | GT | Prediction | Overlay | Error Map)