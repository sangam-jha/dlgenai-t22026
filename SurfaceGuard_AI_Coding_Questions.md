# SurfaceGuard AI — Coding Questions the Proctor Can Ask (with Solutions, Approach & What to Say)

> **Basis:** Your actual notebook (`DL-25f2007833-notebook-t32026`) **+** 200 real proctor responses
> from the Viva Archives (`dl-genai`). Every code block below mirrors *your* implementation so you
> can reproduce it live and explain it line-by-line.
>
> **Your project facts (memorize these numbers — proctors love them):**
> - Task: **multi-label binary semantic segmentation** of 4 defects (`defect_a…defect_d`).
> - Image size: **128 × 800 (H×W)**, RGB, fixed size.
> - Model output: **(B, 4, 128, 800)** — 4 independent sigmoid masks (one per defect).
> - Data: 11,393 images → 45,572 rows (4 per image). Imbalance: defect_c ≈36%, defect_a ≈9.5%,
>   defect_d ≈15%, **defect_b ≈2.75% (rarest)**. ~48% of images are defect-free.
> - Models you built: `fcn_scratch` (0.1M), `unet_vgg11` (18.3M), `unet_resnet34` (24.4M),
>   **`segformer`/MiT-B1 (13.7M, your FINAL_MODEL)**.
> - Loss: `seg_BCE(pos_weight) + Dice + 0.3·cls_BCE(pos_weight)`.
> - Score: **0.7·ForegroundDice + 0.2·FalsePositive + 0.1·EmptyAcc** (all-empty baseline = 0.30; perfect = 1.0).
> - Best val score: **segformer ≈ 0.713** (0.721 tuned). Final submission = 12,000 rows (3,000 test × 4).

---

## How proctors run the coding part (from the archive)
The two most common formats:
1. **"Open a fresh notebook and write X from scratch."** (Most frequent — they want to see you
   actually code, not read.)
2. **"Explain this line / block of YOUR notebook."** (They point at your code, e.g. the
   `clip_grad_norm_`, the `rle_decode`, the `dice_loss`, the attention/skip connection.)

> Archive warning repeated 3×: *"Don't write anything in your notebook you can't explain."*
> Several students failed because they pasted AI-generated code they couldn't reproduce.

---

# CATEGORY A — Write your model / architecture from scratch

## A1. "Write your U-Net (or your actual model) from scratch."
**What to say first:** *"My final model is a SegFormer (MiT-B1) encoder with an MLP decoder built via
`segmentation_models_pytorch`. But the core idea is an encoder–decoder with skip connections, which I
can also write as a plain U-Net. Let me write the U-Net since it shows the idea most clearly."*

**Approach:** DoubleConv block → encoder (downsample with MaxPool) → bottleneck → decoder
(upsample + **concat skip**) → 1×1 conv to 4 channels. Apply sigmoid **only at inference**, not inside
the model (so the loss sees raw logits — important for `BCEWithLogitsLoss`).

```python
import torch, torch.nn as nn

class DoubleConv(nn.Module):
    def __init__(self, in_c, out_c):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_c, out_c, 3, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(out_c, out_c, 3, padding=1), nn.ReLU(inplace=True))
    def forward(self, x): return self.net(x)

class UNET(nn.Module):
    def __init__(self, in_ch=3, n_classes=4, base=32):
        super().__init__()
        self.enc1 = DoubleConv(in_ch, base)
        self.enc2 = DoubleConv(base, base*2)
        self.enc3 = DoubleConv(base*2, base*4)
        self.pool = nn.MaxPool2d(2)
        self.up2  = nn.ConvTranspose2d(base*4, base*2, 2, stride=2)
        self.dec2 = DoubleConv(base*4, base*2)        # base*4 = up2 out + skip
        self.up1  = nn.ConvTranspose2d(base*2, base, 2, stride=2)
        self.dec1 = DoubleConv(base*2, base)          # base*2 = up1 out + skip
        self.head = nn.Conv2d(base, n_classes, 1)     # 1×1 → one channel per defect
    def forward(self, x):
        e1 = self.enc1(x); e2 = self.enc2(self.pool(e1)); e3 = self.enc3(self.pool(e2))
        d2 = self.up2(e3); d2 = self.dec2(torch.cat([d2, e2], 1))   # SKIP CONNECTION
        d1 = self.up1(d2); d1 = self.dec1(torch.cat([d1, e1], 1))   # SKIP CONNECTION
        return self.head(d1)                          # raw logits (B,4,H,W)
```
**Verbalize / follow-ups:**
- *Why skip connections?* They copy encoder features to the decoder so fine spatial detail (defect
  edges) isn't lost by pooling → sharper masks.
- *What if I remove them?* Blurrier boundaries, worse Dice.
- *ConvTranspose vs Upsample+bilinear?* Your SegFormer uses MLP upsampling; your U-Net uses
  ConvTranspose (learnable upsample).
- *Output shape?* For (B,3,128,800) → (B,4,128,800). I verify with a dummy forward pass.

## A2. "Explain your scratch model — is it deep learning? What are its learnable parameters?"
Your `fcn_scratch` is a small CNN (3 conv blocks + classifier head). **Say:** *"Yes, it's a deep
learning model — it has stacked convolutional layers with learned weights and a non-linear ReLU,
trained end-to-end by backprop."* **Learnable parameters** = all weights + biases of the conv layers
and the linear head. Count them:
```python
n = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f"{n/1e6:.2f}M trainable params")   # your fcn_scratch ≈ 0.1M
```
One conv layer params = `(K·K·C_in + 1)·C_out` (the +1 = bias). **Vectorisation** = the conv is
applied as a single matrix-multiply over the im2col-unfolded patch matrix (no Python loop).

## A3. (Surprise) "Write sigmoid / ReLU from scratch" / "Draw the architecture on paper"
```python
import math
def sigmoid(z): return 1.0 / (1.0 + math.exp(-z))      # z = w·x + b
def relu(x):   return max(0.0, x)
```
On paper: draw encoder blocks going down (arrows = MaxPool), bottleneck, decoder going up
(arrows = upsample), and horizontal dashed lines = skip connections. Label each tensor shape.

---

# CATEGORY B — Data: Dataset, DataLoader, RLE, Augmentation

## B1. "Write a custom PyTorch Dataset and DataLoader."
Match your `DefectDataset` (returns image transposed to (C,H,W) and a 4-channel mask):
```python
from torch.utils.data import Dataset, DataLoader
import numpy as np, cv2

class DefectDataset(Dataset):
    def __init__(self, images, index, rle_rows=None, augment=None):
        self.images = images; self.index = index
        self.rle_rows = rle_rows; self.augment = augment
    def __len__(self): return len(self.index)
    def __getitem__(self, i):
        img = self.images[self.index[i]]
        if self.rle_rows is None:                      # test set: no masks
            return torch.from_numpy(img.transpose(2,0,1))
        mask = np.stack([rle_decode(r) for r in self.rle_rows[i]], -1)   # (H,W,4)
        if self.augment:
            o = self.augment(image=img, mask=mask); img, mask = o["image"], o["mask"]
        return (torch.from_numpy(img.transpose(2,0,1)),
                torch.from_numpy(mask.transpose(2,0,1).copy()))
```
**Loader:** `DataLoader(ds, batch_size=16, shuffle=True, num_workers=4, pin_memory=True)`.
**Say:** *"I use `WeightedRandomSampler` to oversample defective images because defect_b is only
~2.75% — otherwise the model barely sees it."*

## B2. "Write RLE encode and decode." (HIGH chance — it's your submission format)
Your convention: **column-major (`order='F'`), 0-indexed starts, spaces as separators.**
```python
H, W = 128, 800
def rle_decode(rle, shape=(H, W)):
    if str(rle).strip() in ("", "nan"):
        return np.zeros(shape, np.uint8)
    nums = np.array(str(rle).split(), dtype=int)
    starts, lengths = nums[0::2] - 1, nums[1::2]
    flat = np.zeros(shape[0]*shape[1], np.uint8)
    for s, l in zip(starts, lengths):
        flat[s:s+l] = 1
    return flat.reshape(shape, order="F")

def rle_encode(mask):
    px = mask.flatten(order="F")
    px = np.concatenate([[0], px, [0]])
    runs = np.where(px[1:] != px[:-1])[0] + 1
    runs[1::2] -= runs[0::2]
    return " ".join(map(str, runs))
```
**Say:** *"RLE stores only the runs of foreground pixels instead of a full bitmap — compact for the
mostly-empty masks in `sample_submission.csv`. One row per `(image_id, defect_type)`; an empty string
means that defect is absent."* Verify round-trip: `rle_encode(rle_decode(rle)) == rle`.

## B3. "What augmentation did you use and why?"
Your `albumentations` pipeline: HorizontalFlip, VerticalFlip, small Affine (scale/translate/rotate),
RandomBrightnessContrast, RandomGamma, GaussNoise, Blur. **Say:** *"Augmentation enlarges the dataset
and forces the model to be invariant to flips/lighting; crucial because defect_b has only ~300
positive samples. I flip **both image and mask together** so labels stay aligned."*

---

# CATEGORY C — Loss Functions (write from scratch — very high chance)

## C1. "Write BCEWithLogitsLoss from scratch (no torch.nn)."
```python
def bce_with_logits(logits, targets):
    # numerically stable:  = max(logits,0) - logits*sigmoid + log(1+exp(-|logits|))
    z = logits.clamp(-10,10)
    loss = torch.clamp(logits, 0) - logits * targets + torch.log1p(torch.exp(-torch.abs(logits)))
    return loss.mean()
```
**Say:** *"I keep the sigmoid fused inside the loss (`BCEWithLogitsLoss`) for numerical stability and
to avoid `log(0)`. I add `pos_weight` because defect pixels are rare — it up-weights the positive
(foreground) class."*

## C2. "Write Dice Loss."
Matches your `dice_loss` (note: you take the mean over the 4 classes):
```python
def dice_loss(logits, targets, eps=1.0):
    probs = torch.sigmoid(logits)
    inter = (probs * targets).sum((0, 2, 3))
    denom = probs.sum((0, 2, 3)) + targets.sum((0, 2, 3))
    return 1 - ((2*inter + eps) / (denom + eps)).mean()
```
**Say:** *"Dice measures overlap of the small defect region, so it directly targets the 70%
Foreground-Dice component of my score and is robust to the huge background/foreground imbalance."*

## C3. "Write Focal Loss."
```python
def focal_loss(logits, targets, gamma=2.0, alpha=0.25):
    p = torch.sigmoid(logits)
    p_t = p*targets + (1-p)*(1-targets)
    w = alpha*targets + (1-alpha)*(1-targets)
    return (-w * (1-p_t)**gamma * torch.log(p_t.clamp(1e-6,1))).mean()
```
**Say:** *"Focal Loss down-weights easy background pixels via `(1-p_t)^γ` and focuses learning on the
hard, rare defect pixels — exactly the imbalance problem in this dataset."*

## C4. "Write your compound loss."
```python
seg_bce = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(PIXEL_POS_WEIGHT))
cls_bce = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(IMAGE_POS_WEIGHT))
def total_loss(seg, cls, targets):
    image_targets = (targets.sum((2,3)) > 0).float()      # (B,4) per-defect presence
    return seg_bce(seg, targets) + dice_loss(seg, targets) + 0.3*cls_bce(cls, image_targets)
```
**Say:** *"I combine pixel-wise BCE (calibration) + Dice (overlap) + a 0.3-weighted image-level
classification head that learns 'is defect X present at all' — this helps the Empty/False-Positive
parts of the score by suppressing spurious single-pixel predictions."*

---

# CATEGORY D — Training & Validation Loop

## D1. "Write a training loop." (live coding — extremely common)
Matches your `train_model` essentials (AdamW + OneCycleLR + AMP + grad-clip + EMA + early stop):
```python
import torch, torch.nn as nn
from torch.amp import autocast, GradScaler

model = build_model().cuda()
ema = copy.deepcopy(model).eval()                      # EMA copy
opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=3e-4,
                                            total_steps=EPOCHS*len(train_loader))
scaler = GradScaler("cuda", enabled=True)

for epoch in range(EPOCHS):
    model.train(); run = 0.0
    for x, y in train_loader:
        x = normalize(x.cuda()); y = y.cuda().float()
        with autocast("cuda", enabled=True):
            seg, cls = model(x); loss = total_loss(seg, cls, y)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        nn.utils.clip_grad_norm_(model.parameters(), 5.0)   # your max_norm=5
        scaler.step(opt); scaler.update(); sched.step()
        ema_update(ema, model, 0.999)                       # EMA_DECAY
        run += loss.item()
```
**Verbalize each line:** optimizer choice (AdamW = Adam + decoupled weight decay, best for
Transformers), scheduler (OneCycleLR warms up then anneals LR), `autocast`/`GradScaler` (mixed
precision → faster, less memory, FP16 weights but FP32 master), gradient clipping (caps exploding
gradients, your `max_norm=5`), EMA (averages weights → smoother, better val).

## D2. "What is `clip_grad_norm_`? Explain the code."
```python
torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
```
**Say:** *"It computes the global L2 norm of all gradients, and if it exceeds 5.0 it scales every
gradient down so the norm equals 5.0. This prevents exploding gradients / NaN loss, common with deep
nets and mixed precision."* (Open effect if removed: training can diverge.)

## D3. "Write a validation loop / forward pass with TTA."
Your `predict_loader` averages horizontal/vertical flips:
```python
@torch.no_grad()
def predict(model, loader, tta=True):
    model.eval(); probs, cls = [], []
    for x, _ in loader:
        x = normalize(x.cuda())
        s, c = model(x); s, c = torch.sigmoid(s), torch.sigmoid(c)
        if tta:
            for dims in [(3,), (2,)]:                      # flip H or W
                sf, cf = model(torch.flip(x, dims))
                s += torch.flip(torch.sigmoid(sf), dims); c += torch.sigmoid(cf)
            s /= 3; c /= 3
        probs.append(s.cpu()); cls.append(c.cpu())
    return torch.cat(probs), torch.cat(cls)
```
**Say:** *"TTA runs the image plus flipped versions and averages probabilities — it smooths predictions
and boosts the Dice score, at ~3× inference cost."*

---

# CATEGORY E — Metrics (write the competition score from scratch)

## E1. "Write Dice / IoU and your competition score."
```python
IMAGE_PIXELS = 128*800
def score_parts(pred_area, inter, true_area, w=(0.7,0.2,0.1)):
    pred_area, inter, true_area = map(np.asarray, (pred_area, inter, true_area))
    pos = true_area > 0; neg = true_area == 0
    dice = (2*inter/np.maximum(pred_area+true_area,1))[pos].mean()
    fp   = 1 - (pred_area[neg]/IMAGE_PIXELS).mean()       # penalize spurious pixels
    empty= (pred_area[neg]==0).mean()                     # correctly empty
    return w[0]*dice + w[1]*fp + w[2]*empty
```
**Say:** *"Dice rewards overlap of real defects (70%). FP-score (20%) = 1 − mean(fraction of image
wrongly flagged on clean pairs), so I must avoid crying wolf. Empty-acc (10%) rewards predicting an
empty mask when the defect is truly absent. All-empty gives 0.30 (just the FP+empty parts), perfect
gives 1.0 — that's why I keep both a segmentation head and a per-defect classification gate."*

## E2. "Why is accuracy a bad metric here?"
*Because ~48% of images are defect-free and defect pixels are a tiny fraction — a model predicting
'all background' scores ~99% accuracy while detecting nothing. Overlap metrics (Dice/IoU) and the
FP/Empty components ignore true-negatives and focus on the rare positive pixels.*

---

# CATEGORY F — "Explain this line of YOUR notebook" (point-at-code)

| Line in your notebook | What to say |
|---|---|
| `starts = numbers[0::2] - 1` | RLE starts are 1-indexed in the file; subtract 1 for 0-indexed numpy. |
| `flat.reshape(shape, order="F")` | Masks stored **column-major** (Fortran order) to match Kaggle/Viva convention. |
| `seg_bce = nn.BCEWithLogitsLoss(pos_weight=...)` | Up-weights rare defect pixels to fight imbalance. |
| `PIXEL_POS_WEIGHT = clip(((1-r)/r)**0.25, 1, 10)` | Inverse-frequency weight, softened (^0.25) and clipped so one class doesn't dominate. |
| `image_targets = (targets.sum((2,3))>0).float()` | Collapses the mask to a per-defect "present?" label for the classification head. |
| `ema_update(ema, model, 0.999)` | Exponential moving average of weights → more stable, higher val score. |
| `scheduler = OneCycleLR(...)` | LR rises then falls each epoch for fast, stable convergence. |
| `scaler.scale(loss).backward()` | Mixed precision: scale loss up so FP16 gradients don't underflow. |
| `keep = (pred_area>=min_area) & (cls_probs>=gate)` | **Post-processing gate**: drop tiny blobs and low-confidence defect predictions (cuts false positives). |
| `WeightedRandomSampler(...)` | Oversamples defective images so rare defects (defect_b) are seen often. |

---

# CATEGORY G — Generic "surprise" coding tasks seen in the archive
These appeared for *some* students (often non-segmentation projects). Be ready, low effort:
- **"Write cosine similarity."** `def cos(a,b): return dot/ (norm(a)*norm(b))` (use `torch.nn.CosineSimilarity` or numpy).
- **"Write a function for the max frequent word in a column."** `Counter(" ".join(df.col).split()).most_common(1)`.
- **"Write sigmoid / ReLU from scratch."** → see A3.
- **"Draw the Transformer architecture on paper and explain."** Embedding → positional encoding →
  N×[Multi-Head Self-Attention → Add&Norm → FFN → Add&Norm] → output. Mention Q,K,V, scaled
  dot-product `softmax(QKᵀ/√d)V`.
- **"What are learnable parameters in a CNN / how many?"** → see A2.

---

# 60-Second live-coding checklist (practice each until fluent, no reference)
- [ ] U-Net with skip concat, output (B,4,H,W), logits not sigmoid inside.
- [ ] `DefectDataset` / `DataLoader` + `WeightedRandomSampler`.
- [ ] `rle_encode` / `rle_decode` (order='F', round-trip check).
- [ ] `bce_with_logits`, `dice_loss`, `focal_loss`, `total_loss`.
- [ ] Training loop: AdamW + OneCycleLR + autocast/GradScaler + `clip_grad_norm_(5)` + EMA.
- [ ] `predict` with TTA flips; `score_parts` (0.7/0.2/0.1).
- [ ] Param count; "why this line" answers for every block above.

> **Final tip from the archive:** When they say *"Can you implement it now?"*, stay calm, write the
> simplest correct version, then add the project-specific details (pos_weight, EMA, TTA) while
> **explaining why** — that's what separates an "excellent" from a "pass".
