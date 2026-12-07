# SurfaceGuard AI — Viva Preparation Guide

> **Built from the Viva Archives** (`the-viva-archives.vercel.app/exams/dl-genai`): 200 real proctor
> responses for the *Deep Learning / GenAI* exam, plus your project problem statement
> (*SurfaceGuard AI: Industrial Surface Anomaly Segmentation*).
>
> The archive shows a very consistent pattern of what examiners ask. This document
> (1) lists **every topic** they probe, (2) arranges them in a **study sequence**, and
> (3) teaches each one in enough depth to answer — and to survive the follow-ups
> *"Why did you use this?", "What happens if you remove it?", "Can you implement it now?"*

---

## How the viva actually goes (from the archive)

Across 200 responses, the strongest recurring signals were:

| What proctors check | How often mentioned |
|---|---|
| GitHub repo + commit history | **~75%** |
| Project report / documentation | **~63%** |
| Coding the model/loss/loop from scratch | **~37%** |
| Weights & Biases (wandb) experiment tracking | **~28%** |
| "Explain THIS line of code" (esp. AI-generated code) | **~22%** |

**Typical flow (30–32 min, per multiple reports):**
1. "Show your GitHub repo. What was your last commit? Why?" → they read your actual code.
2. "Walk me through your project / problem statement."
3. "Which models did you use? Why this one over that one?" → you must know the *structural* difference, not just the name.
4. "Write a part of the model / a loss function / a training loop from scratch in a fresh notebook."
5. "Explain your wandb graphs. Where does your model fail? How would you improve it?"

**The #1 lesson from the archive:** *Never put code in your project you cannot explain.*
Several students got stuck because they knew "model-2 is better than model-1" but not
**why** it is better at the architecture level. Another got criticized for training only 2 epochs
— examiners want to see a real train/val trend (aim for ≥5–6 epochs with logged curves).

> **Golden rule:** Own your project technically. Know *what* you did, *how* it works,
> *why* you chose it, *what breaks*, and *how to code the important parts yourself.*

---

# THE SEQUENTIAL TOPIC ROADMAP

Study in this order — each module builds on the previous.

1. **Module 1 — DL & CNN Fundamentals**
2. **Module 2 — Framing the Project (problem understanding)**
3. **Module 3 — Segmentation Architectures (U-Net → Transformers)**
4. **Module 4 — Loss Functions**
5. **Module 5 — Evaluation Metrics & Your Submission Format**
6. **Module 6 — Training Pipeline**
7. **Module 7 — Data: Dataset, DataLoader, Augmentation**
8. **Module 8 — Parameters vs Hyperparameters**
9. **Module 9 — Transfer Learning & Fine-tuning**
10. **Module 10 — Advanced Techniques (TTA, Ensembling)**
11. **Module 11 — Model Limitations & Failure Analysis**
12. **Module 12 — Coding From Scratch (mandatory practice)**
13. **Module 13 — GitHub, W&B, Report, Documentation**
14. **Module 14 — SurfaceGuard AI Quick-Answer Cheat Sheet**

---
---

# Module 1 — Deep Learning & CNN Fundamentals

### What the proctor asks
- *What is convolution? What is a kernel/filter?*
- *What are stride and padding? What do they do to the output size?*
- *Why do we use ReLU? What are other activation functions?*
- *What is Batch Normalization and why does it help?*
- *Explain backpropagation. What is a gradient?*
- *What are vanishing/exploding gradients?*
- *What is overfitting / underfitting? How do you reduce overfitting?*
- *What are an epoch, a batch, and the learning rate?*

---

### 1.1 Convolution
A convolution slides a small **kernel (filter)** over the input image, computing the
**dot product** at each position. It detects local patterns: edges → textures → parts → objects.

For a 2D convolution, the output spatial size is:

```
out_size = floor( (W - K + 2P) / S ) + 1
```
- `W` = input size, `K` = kernel size, `P` = padding, `S` = stride.

- **Stride = 2** → downsamples (halves size), sees the image at a coarser step.
- **Padding = 'same'** (P chosen so out = in) keeps spatial size; **valid** (P=0) shrinks it.

**Why convolution and not a fully-connected layer?**
- *Parameter sharing*: the same kernel is reused everywhere → far fewer weights.
- *Local connectivity*: each output depends only on a local region → captures spatial structure.
- Translation equivariance: a feature learned in one location works everywhere.

### 1.2 Activation functions
Turn linear operations into non-linear ones (so the network can model complex functions).
- **ReLU** `max(0, x)` — most common in CNNs; cheap, kills dead negatives, but can "die" (neurons stuck at 0).
- **Sigmoid** `1/(1+e^-x)` → squashes to (0,1). Used at the **output** for per-pixel probability in binary segmentation (one class per channel).
- **Softmax** → squashes a vector to a probability distribution summing to 1 (multi-class).
- **Tanh** → (-1,1).

> **Follow-up likely:** *"What happens if you use no activation?"* → the whole stack of layers
> collapses into **one** linear transformation — the network cannot learn anything non-linear.

### 1.3 Batch Normalization
Normalizes each feature across the batch to (mean 0, variance 1), then scales/shifts with
learnable γ, β. **Why:** stabilizes and speeds up training, lets you use higher learning rates,
and acts as mild regularization (reduces overfitting). Usually placed **after** a conv and
**before** the activation.

### 1.4 Backpropagation & gradients
- A **gradient** is the vector of partial derivatives of the loss w.r.t. each parameter — it
  points in the direction of steepest *increase* of loss.
- **Backpropagation** is the chain rule applied layer-by-layer, from output back to input,
  to compute every gradient efficiently. Training then does **gradient descent**: `w ← w - lr · ∂L/∂w`.
- **Vanishing gradient**: gradients get tiny in early layers (common with sigmoid/tanh + many
  layers) → early layers barely learn. **Exploding gradient**: gradients blow up → loss NaN.
- Fixes: ReLU/BatchNorm, residual (skip) connections, gradient clipping, careful init, lower LR.

### 1.5 Overfitting / underfitting
- **Underfitting**: model too simple / undertrained → high train **and** val error.
- **Overfitting**: model memorizes training data → train error low but val error high.
- **Regularization tools**: dropout, weight decay (L2), BatchNorm, data augmentation, early
  stopping, reducing model capacity.

### 1.6 Epoch / Batch / Learning rate
- **Epoch** = one full pass over the dataset.
- **Batch size** = number of samples per weight-update step.
- **Learning rate (LR)** = step size in gradient descent. Too high → diverge/oscillate; too low →
  slow / stuck in local minima.

> **Follow-ups:** *"What happens if you increase the LR?"* (faster but may diverge).
> *"Increase batch size?"* (stabler gradients, needs larger LR, less frequent updates per epoch).

---
---

# Module 2 — Framing the Project (Problem Understanding)

### What the proctor asks
- *What is your project's objective?*
- *Is it classification, object detection, or semantic segmentation?*
- *What is the difference between classification and segmentation?*
- *What are your input and output shapes? How many classes?*
- *What is class imbalance? How did you handle it?*
- *What is pixel-level / background imbalance, and why is it a problem in segmentation?*

### 2.1 Three vision tasks (know the contrast)
| Task | Output | Example for SurfaceGuard |
|---|---|---|
| **Classification** | one label per image | "This surface is defective" |
| **Object detection** | boxes + labels | "Defect at (x,y,w,h)" |
| **Semantic segmentation** | a label **per pixel** | a mask showing exactly which pixels are defective |

**SurfaceGuard AI is semantic (anomaly) segmentation** with **4 defect categories**
(`defect_a … defect_d`). For *each* image you must predict, **per defect type**, a pixel mask
saying where that specific anomaly occurs.

> Important nuance: the submission asks for **one mask per (image × defect_type)**. So you are
> effectively doing **4 binary segmentation problems** (defect present or not, per category),
> not a single 4-class map. An empty mask means "this defect type is absent in this image."

### 2.2 Input / output shapes (memorize YOUR numbers)
- **Input:** `(batch, 3, H, W)` — 3 = RGB channels. (Typical resize: 256×256 or 512×512.)
- **Output:** `(batch, 4, H, W)` if you predict all 4 defect types in one head with a sigmoid
  per channel (4 independent binary masks), **or** 4 separate single-channel outputs
  `(batch, 1, H, W)` per defect type.
- Explain the **shape change through every major block** (e.g. 256→128→64→32→64→128→256 via
  encoder downsampling and decoder upsampling).

### 2.3 Imbalance — the central challenge of this project
- **Class imbalance:** most images have *no* defect, and even defective images are mostly
  healthy background. Defect pixels are a tiny fraction → a model that predicts "all background"
  can look 99% accurate while detecting **nothing**.
- **Pixel-level / background imbalance:** within one image, background dominates. Standard
  cross-entropy is fooled by this.
- **How you handle it (pick the ones you actually used and be ready to justify):**
  - **Dice / Focal loss** (focus on the rare positive pixels) instead of plain BCE.
  - **Class / pixel weighting** in the loss.
  - **Data balancing:** stratify so defective images appear often; possibly oversample defects.
  - **Threshold tuning** on the probability map.

> **Follow-up:** *"Why is accuracy a bad metric here?"* → Because of extreme imbalance,
> predicting all-background yields misleadingly high accuracy while missing every real defect.
> You need overlap-based metrics (Dice/IoU) and explicit false-positive/empty handling.

---
---

# Module 3 — Segmentation Architectures

### What the proctor asks
- *Explain U-Net. What are encoder, decoder, skip connections, bottleneck?*
- *Why MaxPool2D? Why ConvTranspose2D?*
- *What is ResNet-34? What is a residual/skip connection?*
- *What is DeepLabV3 and how does it work (dilated/atrous conv, ASPP)?*
- *What are MiT-B0/B4/B5 / SegFormer — Transformer-based segmentation?*
- *What is UPerNet?*
- *Difference between CNN-based and Transformer-based? Between pretrained and training from scratch?*

### 3.1 The encoder–decoder idea
Segmentation needs **both**:
- **Encoder** (contracting path): a stack of convs + pooling that extracts features and
  **downsamples** → captures *what* and *where* at coarse resolution.
- **Decoder** (expanding path): **upsamples** back to full resolution to produce a per-pixel mask.
- **Bottleneck:** the lowest-resolution, most semantic layer in the middle.

### 3.2 U-Net (the classic you MUST be able to draw & code)
```
Input → [Conv blocks + MaxPool]×4  (encoder, H/2 each time)
        → bottleneck
        → [ConvTranspose + concat skip + Conv blocks]×4  (decoder)
        → 1×1 conv → sigmoid (per defect channel)
```
- **Skip connections** copy encoder feature maps across to the decoder at the same resolution
  and **concatenate** them. **Why:** they restore fine spatial/localization detail that pooling
  throws away, so edges/boundaries of defects stay sharp.
- **MaxPool2D** halves spatial size, doubles receptive field, adds translation invariance.
- **ConvTranspose2d** (transposed convolution) upsamples — learns to "paint" features back to
  higher resolution (alternative: bilinear upsampling + conv).

> **Follow-up:** *"What happens if you remove skip connections?"* → blurrier masks, worse
> boundary localization, because the decoder loses fine detail.

### 3.3 ResNet / ResNet-34 (used as the encoder)
- A **residual block**: `output = F(x) + x` (a skip connection around a few conv layers).
- **Why residuals:** they let gradients flow directly backward through the identity path,
  solving vanishing gradients so you can train very deep networks. ResNet-34 = 34 layers,
  pre-trained on ImageNet → great generic features for transfer learning.

### 3.4 DeepLabV3
- Uses **dilated (atrous) convolutions** — convolutions with holes (dilation > 1) that enlarge
  the **receptive field without losing resolution**, so you keep spatial detail while seeing
  context.
- **ASPP (Atrous Spatial Pyramid Pooling):** parallel dilated convs at several rates + global
  pooling → captures multi-scale context. Strong for objects at different sizes.

### 3.5 Transformer-based: MiT (Mix Vision Transformer) / SegFormer, and UPerNet
- **CNNs** look at local neighborhoods; **Transformers** (MiT) use **self-attention** to relate
  **any** two pixels regardless of distance → excellent at global context.
- **MiT-B0/B4/B5:** "B" = base model size; B0 smallest/fastest, B4/B5 larger/more accurate.
- **SegFormer:** MiT encoder + a lightweight MLP decoder. **UPerNet:** a decoder head that
  aggregates multi-level features from a Transformer (or CNN) backbone — flexible "kit" you can
  bolt onto many encoders.

> **Follow-up:** *"Why is model-2 better than model-1 at the architecture level?"* — this is the
> trap students hit. Prepare a concrete answer, e.g. *"Model-2 swapped the U-Net CNN encoder for a
> pretrained MiT-B4 Transformer encoder; the self-attention gives it a much larger effective
> receptive field, so it captured long-range scratch patterns better, raising Dice by X%."*

### 3.6 Pretrained vs from scratch
- **Pretrained** (ImageNet weights): the encoder already knows edges/textures/objects → faster
  convergence, needs less data, usually better. **Fine-tuning** = unfreezing and training further.
- **From scratch:** trains all weights randomly — needs lots of data/time, rarely beats
  pretrained for small datasets.

---
---

# Module 4 — Loss Functions

### What the proctor asks
- *What is BCE? What is BCEWithLogitsLoss? Difference?*
- *What is Dice Loss? Focal Loss?*
- *Why Focal Loss for imbalanced data?*
- *What is a compound/combined loss and why did you choose yours?*
- **Be ready to WRITE your loss from scratch in a fresh notebook — every import, every tensor op.**

### 4.1 Logits vs Probability (foundation)
- The final layer outputs **logits** (raw, unbounded scores). Apply **sigmoid** `σ(x)=1/(1+e^-x)`
  to get a **probability** in (0,1). Never apply sigmoid *and then* `BCELoss` — use
  `BCEWithLogitsLoss` which does both inside one numerically-stable function.

### 4.2 Binary Cross Entropy
For one pixel, with label `y∈{0,1}` and predicted probability `p`:
```
BCE = -( y·log(p) + (1-y)·log(1-p) )
```
- `BCEWithLogitsLoss` = `sigmoid` + `BCE` fused (stable, avoids log(0)).
- **Problem:** on imbalanced data it's dominated by the easy background pixels.

### 4.3 Dice Loss (overlap-based — central for SurfaceGuard)
Dice coefficient between prediction `P` and target `Y` (treated as sets of pixels):
```
Dice = 2 |P ∩ Y| / (|P| + |Y|)
```
With soft probabilities and a smoothing constant `ε` to avoid divide-by-zero:
```
Dice = (2·Σ p_i y_i + ε) / (Σ p_i + Σ y_i + ε)
DiceLoss = 1 - Dice
```
**Why it matters here:** Dice directly rewards **overlap of the small defect region** and is
imbalance-robust — exactly what the 70% Foreground-Dice component of your score rewards.

### 4.4 Focal Loss
```
p_t = p if y=1 else 1-p
Focal = -α (1 - p_t)^γ · log(p_t)
```
- `(1-p_t)^γ` **down-weights easy examples** (well-classified pixels) and focuses training on
  **hard, rare defect pixels**. `γ` (e.g. 2) controls focusing; `α` balances classes.

### 4.5 Compound loss (what you most likely use)
```
loss = λ_BCE · BCEWithLogits + λ_Dice · DiceLoss      # or + λ_Focal · Focal
```
Combining **BCE** (pixel-wise probability calibration) with **Dice** (overlap) gives stable,
well-localized training — the standard choice for medical/industrial segmentation.

> **Follow-up:** *"Why this exact λ?"* → have a reason (e.g. "Dice dominated early training
> because masks are tiny, so I set λ_Dice=1, λ_BCE=0.5; I validated on the val set.").

---
---

# Module 5 — Evaluation Metrics & Your Submission Format

### What the proctor asks
- *What is IoU? What is Dice Score? Difference between them?*
- *Why is accuracy not good for imbalanced segmentation?*
- *What are precision, recall, false positives, false negatives?*
- *Explain your competition's scoring (Foreground Dice / False Positive / Empty).*
- *How are masks encoded (RLE)? Can you decode/encode RLE?*

### 5.1 IoU and Dice (the real metrics)
```
IoU  = |P ∩ Y| / |P ∪ Y|  = TP / (TP + FP + FN)
Dice = 2|P ∩ Y| / (|P|+|Y|) = 2·TP / (2·TP + FP + FN)
```
- Dice ≈ `2·IoU / (1+IoU)`; **Dice is always ≥ IoU** for the same prediction (more forgiving).
- Both ignore true negatives (background), so they aren't fooled by the dominant background.

Your competition score (from the problem statement):
```
Final = 0.70 · ForegroundDice  +  0.20 · FalsePositiveScore  +  0.10 · EmptyPredictionAccuracy
```
- **Foreground Dice (70%):** overlap of your predicted mask with ground truth *when a defect is present*.
- **False Positive Score (20%):** penalizes predicting a defect on `(image, defect_type)` pairs
  that are actually empty → **don't cry wolf**.
- **Empty Prediction Accuracy (10%):** reward for *correctly* predicting an empty mask (no defect).

> **Implication for your model:** you must (a) localize defects precisely (Dice), (b) avoid
> spurious detections on clean surfaces (FP), and (c) confidently say "nothing here" when true
> (Empty). Threshold and a small-area suppression help with (b)/(c).

### 5.2 Precision / Recall / F1 (pixel or image level)
- **Precision** = TP/(TP+FP): of what you flagged, how much was real.
- **Recall** = TP/(TP+FN): of real defects, how many you found.
- **False Positive** = flagged but not real; **False Negative** = real but missed.
- **F1** = harmonic mean of precision & recall.

### 5.3 RLE (Run-Length Encoding) — your submission format
The `sample_submission.csv` has columns `ID, image_id, defect_type, mask_rle`, with **one row per
(image_id × defect_type)**. An empty `mask_rle` = "no pixels of this defect."

RLE stores only the *runs* of foreground pixels (起始 position + length) instead of a full bitmap
— compact for mostly-empty masks.

**Encode (mask → RLE string):**
```python
import numpy as np
def mask2rle(mask):                 # mask: 2D numpy, 0/1, dtype uint8
    pixels = mask.flatten(order='F')     # column-major, Kaggle/Viva convention
    pixels = np.concatenate([[0], pixels, [0]])
    runs = np.where(pixels[1:] != pixels[:-1])[0]
    runs[1::2] -= runs[::2]               # length = end - start
    return ' '.join(map(str, runs)) if len(runs) else ''
```
**Decode (RLE string → mask):**
```python
def rle2mask(rle, H, W):
    if not rle: return np.zeros((H, W), np.uint8)
    runs = np.array(rle.split(), dtype=int)
    starts, lengths = runs[0::2], runs[1::2]
    mask = np.zeros(H*W, np.uint8)
    for s, l in zip(starts, lengths):
        mask[s:s+l] = 1
    return mask.reshape((H, W), order='F')
```
> **Follow-up:** *"Why RLE and not a PNG per row?"* → the submission is a CSV; RLE packs a sparse
> mask into a single text field efficiently.

---
---

# Module 6 — Training Pipeline

### What the proctor asks
- *What is an optimizer? SGD vs Adam vs AdamW?*
- *What is weight decay? A learning-rate scheduler? ReduceLROnPlateau?*
- *Mixed-precision training — what are FP16/FP32, autocast, GradScaler?*
- *What is gradient clipping?*
- *How do you save/load checkpoints? How do you monitor train/val loss?*

### 6.1 Optimizers
- **SGD (+momentum):** simple, generalizes well, needs careful LR tuning, slower to converge.
- **Adam:** adaptive per-parameter LR using 1st & 2nd moment estimates → fast, robust default.
- **AdamW:** like Adam but applies **weight decay decoupled** from the gradient → better
  regularization, standard for Transformers (MiT/SegFormer).

### 6.2 Weight decay & scheduler
- **Weight decay** = L2 regularization: subtract `λ·w` from weights each step → keeps weights
  small, reduces overfitting.
- **Scheduler** adjusts LR during training. **ReduceLROnPlateau** drops LR when val loss stalls —
  helps squeeze out final gains. Others: StepLR, CosineAnnealing.

### 6.3 Mixed-precision (FP16/FP32)
- **FP32** = 32-bit floats (precise). **FP16** = 16-bit (half) → ~2× less memory, ~faster on
  modern GPUs (Tensor Cores).
- **autocast** runs parts of the network in FP16 automatically.
- **GradScaler** scales the loss up before backward pass so FP16 gradients don't underflow to 0,
  then unscales before the optimizer step.

```python
scaler = torch.cuda.amp.GradScaler()
with torch.cuda.amp.autocast():
    out = model(x); loss = criterion(out, y)
scaler.scale(loss).backward()
scaler.step(optimizer); scaler.update()
```

### 6.4 Gradient clipping
`torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)` — caps gradient magnitude to
prevent exploding gradients / NaN, common with RNNs and unstable training.

### 6.5 Checkpoints & monitoring
```python
torch.save({'epoch': e, 'model': model.state_dict(),
            'opt': optimizer.state_dict(), 'loss': val_loss}, 'ckpt.pth')
ckpt = torch.load('ckpt.pth'); model.load_state_dict(ckpt['model'])
```
Monitor **train vs val loss** each epoch; if val loss rises while train keeps falling →
**overfitting** → stop / add regularization / use early stopping. (Archive tip: log ≥5–6 epochs
so the trend is visible on wandb.)

---
---

# Module 7 — Data: Dataset, DataLoader, Augmentation

### What the proctor asks
- *Write a custom PyTorch Dataset and DataLoader.*
- *What augmentation did you use and why?*
- *How did you split train/val?*

```python
class SurfaceDataset(Dataset):
    def __init__(self, df, img_dir, mask_dir, transform=None):
        self.df = df; self.img_dir = img_dir; self.mask_dir = mask_dir
        self.tf = transform
    def __len__(self): return len(self.df)
    def __getitem__(self, i):
        row = self.df.iloc[i]
        img = Image.open(f"{self.img_dir}/{row.image_id}.jpg").convert("RGB")
        mask = rle2mask(row.mask_rle, H, W)          # one channel per defect handled upstream
        if self.tf: img, mask = self.tf(img, mask)
        return ToTensor()(img), ToTensor()(mask)

loader = DataLoader(ds, batch_size=8, shuffle=True, num_workers=4)
```
- **DataLoader** batches, shuffles, and parallel-loads samples.
- **Augmentation (flips, rotations, brightness):** artificially grows data, forces the model to
  learn invariant features, reduces overfitting. **Important:** apply the *same* random transform
  to image **and** mask so labels stay aligned.

---
---

# Module 8 — Parameters vs Hyperparameters

| | Parameters | Hyperparameters |
|---|---|---|
| Defined | Learned during training | Set before/during training |
| Examples | weights, biases, filters | LR, batch size, epochs, optimizer, dropout, #layers |
| Count question | *"How many trainable params does your model have?"* | *"How did you choose the LR?"* |

**Trainable-params estimate (be able to show it):**
- Conv layer: `params = (K·K·C_in + 1) · C_out` (the +1 = bias). Multiply by (H_out·W_out) →
  **no**, that's the output; params are weight-count only, independent of spatial size.
- Sum across all layers; verify with `sum(p.numel() for p in model.parameters() if p.requires_grad)`.

**Effect intuition:** higher LR → faster but risky; larger batch → smoother gradient, needs bigger
LR; more epochs → more learning but overfitting risk; more filters/layers → more capacity.

---
---

# Module 9 — Transfer Learning & Fine-tuning

- **Transfer learning:** reuse a model pretrained on a big dataset (ImageNet) as a feature
  extractor for your task → needs less data, trains faster.
- **Fine-tuning:** after loading pretrained weights, continue training (often unfreeze later
  layers first, then all) to adapt to your domain (industrial surfaces).
- **Why it helps SurfaceGuard:** defect textures differ from ImageNet, but low-level edges/corners
  transfer well; fine-tuning adapts high-level features to scratches/cracks.

---
---

# Module 10 — Advanced Techniques (only if you implemented them)

- **Test-Time Augmentation (TTA):** at inference, run the image through several augmented versions
  (flips/rotations), average the predicted probabilities → more robust prediction.
- **Model ensembling:** average outputs of several trained models → lowers variance, boosts
  Dice. *Difference from TTA:* ensembling = multiple **models**; TTA = one model, multiple
  **augmented copies** of one input.
- **Horizontal/vertical flipping** common; average the flipped-back probability maps.

---
---

# Module 11 — Model Limitations & Failure Analysis

### What the proctor asks
- *Where does your model fail? Which images give wrong predictions?*
- *Does it struggle with small defects, complex backgrounds, boundaries?*
- *False positives / false negatives — give examples.*
- *How would you improve it?*

**Prepare a "Limitations" section** with before/after image pairs:
- Small/thin defects (scratches) → missed (false negatives) because few pixels.
- Noisy / textured backgrounds → spurious detections (false positives).
- Blurry boundaries → Dice drops at edges.
- Class imbalance → biased toward "no defect".

**Improvements to propose (concrete):** stronger Dice/Focal weighting, more aggressive
augmentation, TTA/ensembling, a better backbone (MiT-B4 vs B0), CRF/refinement for boundaries,
hard-negative mining, more training epochs with scheduler, larger annotated dataset.

---
---

# Module 12 — Coding From Scratch (MANDATORY practice)

The archive's single most repeated warning: **don't just read your notebook — code it fresh.**
Practise, with no reference, in a clean notebook:

1. A **U-Net** (encoder/decoder, skip concat, ConvTranspose).
2. A **custom Dataset + DataLoader** (Module 7).
3. A **training loop** (forward, loss, backward, step, scheduler).
4. A **validation loop** computing Dice/IoU.
5. **BCEWithLogitsLoss**, **DiceLoss**, **FocalLoss**, **compound loss** (Module 4).
6. **Optimizer + scheduler** init.
7. **Mixed-precision** block (Module 6.3).
8. **RLE encode/decode** (Module 5.3).

For every line, know: *what it does, why it's needed, what happens if you remove it.*

---
---

# Module 13 — GitHub, W&B, Report, Documentation

### What the proctor asks
- *Show your GitHub. What was your last commit? Why those changes?*
- *Explain your commit history and each major file.*
- *Show your wandb graphs. Why did you stop at N epochs? Where's overfitting?*
- *Explain your report / notebook. Does it match your code?*

**Keep your repo viva-ready:**
- Clean **README** (objective, dataset, method, architecture diagram, results table).
- Meaningful **commit history** (not "fix", "fix2", "asdf").
- **wandb** runs with train/val loss, Dice/IoU curves, and at least 5–6 epochs.
- A **project report** that *truthfully* reflects your code.
- Notebooks with readable code + outputs (training graphs, sample predictions).

> **Rule from the archive:** *"Don't write anything in your notebook you can't explain."*

---
---

# Module 14 — SurfaceGuard AI Quick-Answer Cheat Sheet

Memorize crisp, defensible answers for *your* project:

- **Objective:** Build a vision system that, for each industrial surface image, finds anomalies,
  identifies their **type** (4 defect categories), and **localizes** them at the pixel level.
- **Task type:** Per-pixel **binary semantic segmentation**, done as **4 independent
  (image × defect_type)** mask predictions.
- **Input/Output:** `(3, H, W)` → `(4, H, W)` (sigmoid per channel) or 4 single-channel masks.
- **Why sigmoid + BCE/Dice (not softmax):** each defect type is independent; a pixel can belong to
  none or one type; it's 4 binary problems.
- **Main challenge:** extreme **background/defect pixel imbalance** → use Dice/Focal + compound loss.
- **Architecture choice:** e.g. *U-Net with a pretrained MiT-B4 encoder* — skips keep boundaries
  sharp; Transformer attention captures long scratch patterns; pretrained weights speed training.
- **Metric that matters most:** **Foreground Dice (70%)** → Dice loss aligns training with it.
- **Avoiding false positives (20%):** threshold tuning + discard tiny predicted regions.
- **Empty predictions (10%):** model must confidently output empty masks on clean surfaces.
- **Submission:** one row per `(image_id, defect_type)` with `mask_rle`; empty string = no defect.
- **Improvements:** TTA/ensembling, better backbone, more epochs+scheduler, boundary refinement,
  more labeled data, hard-negative mining.

---

## Final checklist before the viva
- [ ] Can explain the problem statement in 2 sentences.
- [ ] Can draw/code your architecture and name every block's job.
- [ ] Know input→output shapes and trainable-param count.
- [ ] Can derive/write BCE, Dice, Focal, compound loss from scratch.
- [ ] Can explain every loss/optimizer/scheduler choice with a "why".
- [ ] Can code Dataset/DataLoader, train loop, val loop, RLE, mixed precision.
- [ ] GitHub clean; wandb shows ≥5–6 epochs with visible trend.
- [ ] Have a written "Limitations & Improvements" section with example images.
- [ ] No code in the repo you cannot explain line-by-line.

*Good luck — own your project and you'll ace it.*
