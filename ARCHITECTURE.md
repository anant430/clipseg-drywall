# System Architecture

---

## Base Model: CLIPSeg

| Property | Value |
|---|---|
| Paper | Lüddecke & Ecker, CVPR 2022 — "Image Segmentation Using Text and Image Prompts" |
| HuggingFace ID | `CIDAS/clipseg-rd64-refined` |
| Backbone | CLIP ViT-B/16 — patch size 16, image encoder only |
| Decoder variant | rd64 — 4-layer transformer decoder, 64-dim hidden |
| Native output resolution | 88×88 logits |
| Input resolution (this project) | 352×352 (4× native) |
| Total parameters | 150.7M |
| Conditioning mechanism | FiLM (Feature-wise Linear Modulation) at every decoder layer via CLIP text encoder |

CLIPSeg works by encoding the input text prompt through CLIP's text encoder, then injecting the resulting text embedding into the decoder via FiLM conditioning. This means the same decoder weights produce different segmentation outputs for different text prompts — no task-specific heads, no lookup tables.

---

## Fine-Tuning Architecture

```
Input Image (352×352×3)
│
├──────────────────────────────────────┐
│  CLIP ViT-B/16 Backbone              │ ← lr = 1e-6  (functionally frozen)
│  Patch size: 16 × 16                 │   300:1 ratio prevents forgetting
│  Sequence length: (352/16)² = 484    │
└──────────────────┬───────────────────┘
                   │ visual features
                   │
     ┌─────────────▼─────────────────┐
     │  CLIP Text Encoder            │ ← frozen at pretraining weights
     │  Input: text prompt string    │   produces conditioning vector
     └─────────────┬─────────────────┘
                   │ text embedding (FiLM)
                   │
     ┌─────────────▼─────────────────┐
     │  CLIPSeg Decoder (rd64)       │ ← lr = 3e-4  (fully trained)
     │  4-layer transformer          │   FiLM conditioning at each layer
     │  64-dim hidden                │
     └─────────────┬─────────────────┘
                   │ logits (88×88)
                   │
     ┌─────────────▼─────────────────┐
     │  Bilinear Upsample            │   F.interpolate → 352×352
     └─────────────┬─────────────────┘
                   │ probabilities (sigmoid)
                   │
     ┌─────────────▼──────────────────────────────────┐
     │  Masked-Index Task Router                       │
     │                                                 │
     │  crack_mask = [p in CRACK_PROMPT_SET for p in prompts]
     │                                                 │
     │  if prompt ∈ CRACK_PROMPT_SET:                  │
     │    → FocalTversky(α=0.1, β=0.9) × 0.6          │
     │      + SoftClDice × 0.4                         │
     │  else:                                          │
     │    → FocalTversky(α=0.4, β=0.6) × 1.0          │
     └─────────────────────────────────────────────────┘
```

---

## Loss Functions

### FocalTverskyLoss (Abraham & Khan, arXiv:1810.07842)

```
Tversky(p, g) = TP / (TP + α·FP + β·FN + ε)

FocalTversky  = mean( (1 - Tversky_i)^γ )

γ = 1.33  (γ ≥ 1.0 per original paper — focuses loss on hard examples)
ε = 1e-6  (smoothing)
```

The α/β parameters control the FP/FN trade-off:

- **Taping** — α=0.4, β=0.6: moderate recall bias. Tape regions occupy a significant portion of the image; missed regions are costly but the model can lean on contextual cues.
- **Cracks** — α=0.1, β=0.9: aggressive recall bias. Crack pixels are 2–8% of image area. Failing to detect a crack entirely (high FN) is far more damaging to mIoU than a small number of false positive activations.

### SoftClDiceLoss (Shit et al., CVPR 2021)

> "clDice — a Novel Topology-Preserving Loss Function for Tubular Structure Segmentation"

SoftClDice computes a differentiable approximation of the skeleton (centerline) of the predicted and ground-truth masks using iterative soft erosion/dilation operators, then computes Dice on the skeleton representations. This penalises topological disconnections (missing crack segments) more than pixel-level overlap losses.

```python
# Soft morphological operators used in skeleton extraction
def _soft_erode(x):   return -F.max_pool2d(-x, kernel_size=3, stride=1, padding=1)
def _soft_dilate(x):  return  F.max_pool2d( x, kernel_size=3, stride=1, padding=1)
# Skeleton = iterative subtraction of opened version from original (5 iterations)
```

**Why cracks only:** Wide blob regions (taping) would have their skeleton collapse to a thin medial axis. Training with clDice on taping would push the model to predict a thin centerline through the tape region, radically reducing IoU for that task. The loss is architecturally correct only for thin, linear structures.

---

## Prompt Engineering

### Prompt Sets (from PROMPTS dict, Cell 3)

**Taping:**
1. `"segment taping area"` ← primary
2. `"segment joint tape"`
3. `"segment drywall seam"`
4. `"segment wall joint"`
5. `"highlight taping region"`

**Cracks:**
1. `"segment crack"` ← primary
2. `"segment wall crack"`
3. `"segment fracture"`
4. `"highlight crack"`
5. `"detect crack"`

### Ensemble Strategy

At inference: each prompt generates a probability map via 3-flip TTA (original + hflip + vflip) → 3 maps averaged → 1 map per prompt. The 5 per-prompt maps are averaged → final aggregated probability map → task threshold applied.

Total forward passes per image: 5 prompts × 3 TTA flips = **15 forward passes**.

### Prompt-to-Task Routing

Prompts are routed to their task loss at training time using a keyword-matching classifier:

```python
CRACK_KW  = {"crack", "fracture", "hairline", "fissure", "split", "defect", "wall crack"}
TAPING_KW = {"tape", "taping", "joint", "seam", "drywall seam", "compound", "taping area"}

def canonical_class(prompt: str) -> str:
    p = prompt.lower()
    if any(k in p for k in CRACK_KW):  return "cracks"
    if any(k in p for k in TAPING_KW): return "taping"
    return "taping"  # default fallback
```

---

## Data Pipeline

```
Roboflow Download (COCO JSON format)
│
├─ Taping: polygon_masks=False → bbox fallback
│  cv2.fillPoly on bbox corners → raster mask
│
└─ Cracks: polygon_masks=True
   cv2.fillPoly on polygon vertices → raster mask
│
70 / 15 / 15 Re-split (random.Random(42))
│  Pools all splits, reshuffles, re-divides
│  Eliminates Roboflow's 4-image crack test set
│
┌──────────────────────────────┐
│  Train Augmentations         │  (Cell 6 — Albumentations)
│  RandomResizedCrop           │
│  CLAHE (p=0.5)               │
│  Flips, Rotate90             │
│  ShiftScaleRotate            │
│  GridDistortion (safe)       │
│  Colour jitter (OneOf)       │
│  GaussNoise, GaussBlur       │
│  CoarseDropout               │
└──────────────┬───────────────┘
               │
   CLIPSegProcessor
   (CLIPFeatureExtractor + tokenizer)
   Resizes to 352×352, normalises with CLIP stats
   Tokenises prompt text
               │
   DataLoader (batch=8, num_workers=2, shuffle=True for train)
   ConcatDataset(taping_train + cracks_train)
   Per-sample prompt randomly sampled from task's 5 prompts
```

---

## Inference Pipeline

```
Test Image (any resolution)
│
├─ max(W,H) ≤ 512px?
│   YES → direct 3-flip TTA on full image
│
└─ max(W,H) > 512px?
    NO  → Sliding window tiler
          tile=352, stride=176 (50% overlap)
          accumulate prob maps at full res
          divide by overlap count
│
5-Prompt Loop
│  For each prompt in PROMPTS[task]:
│    3-flip TTA: {original, hflip, vflip}
│    → 3 prob maps at 88×88
│    → bilinear upsample to image resolution
│    → mean across 3 flips → 1 prob map
│
Mean across 5 prompt prob maps
│
Task-specific threshold
│  taping: 0.65
│  cracks: 0.50
│
Post-processing
│  morphological close
│    cracks: ellipse kernel r=2 (5×5)
│    taping: ellipse kernel r=5 (11×11)
│  connected component filter
│    cracks: min_area = 20px
│    taping: min_area = 300px
│
Save PNG mask
  single-channel, {0, 255}
  filename: {image_stem}__{prompt}.png
```

---

## Training Loop Design

```
For each epoch:
│
│  For each batch in ConcatDataset(taping + cracks):
│  │
│  │  Forward pass (float16 autocast)
│  │  logits (B, 88, 88)
│  │  → bilinear upsample → (B, 352, 352)
│  │
│  │  crack_mask = [p in CRACK_PROMPT_SET for p in batch_prompts]
│  │
│  │  loss = 0
│  │  if any crack samples in batch:
│  │    loss += crak_loss_fn(logits[crack_mask], gt[crack_mask])
│  │             × (n_crack_samples / batch_size)
│  │  if any taping samples in batch:
│  │    loss += tape_loss_fn(logits[~crack_mask], gt[~crack_mask])
│  │             × (n_tape_samples / batch_size)
│  │
│  │  scaler.scale(loss).backward()
│  │  clip_grad_norm_(model.parameters(), max_norm=1.0)
│  │  scaler.step(optimizer)
│  │
│  Val: evaluate on tape_val_loader + crak_val_loader
│       combined_mIoU = (tape_mIoU + crak_mIoU) / 2
│       save checkpoint if combined_mIoU > best
│
│  Early stopping: patience=20 epochs without improvement
│
LR Schedule: LinearWarmup(3 epochs) → CosineAnnealingLR(T_max=100)
Optimiser: AdamW(lr_decoder=3e-4, lr_backbone=1e-6, weight_decay=1e-4)
```

---

## Reproducibility

All stochastic components are seeded with `SEED=42`:

| Component | Seed call |
|---|---|
| Python stdlib | `random.seed(42)` |
| NumPy | `np.random.seed(42)` |
| PyTorch CPU | `torch.manual_seed(42)` |
| PyTorch CUDA | `torch.cuda.manual_seed_all(42)` |
| cuDNN | `deterministic=True`, `benchmark=False` |
| Data splits | `random.Random(42).shuffle()` |
| PYTHONHASHSEED | `os.environ["PYTHONHASHSEED"] = "42"` |
