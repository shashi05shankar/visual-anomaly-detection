# Visual Anomaly Detection

Industrial defect detection trained on **defect-free images only** — no labelled defects,
no defect classes, no supervision. Fitted on a Kaggle GPU, served from CPU.

```
    normal images only                                   any image
           │                                                  │
           ▼                                                  ▼
    frozen ResNet-18  ──►  per-patch-position Gaussian  ──►  Mahalanobis distance
    (ImageNet, eval)       (784 positions, closed form)      ──►  score + heatmap
```

Every number in [Results](#results) is read out of `artifacts/metrics.json`, written by an
actual fitting run. Nothing is estimated, quoted from a paper, or typed by hand.

---

## The problem

Supervised defect detection needs labelled defects. Factories do not have them. A line
running at 99% yield produces defects that are rare, varied, and often *novel* — the
scratch you have never seen is exactly the one you most need to catch. Collecting a
balanced labelled dataset means waiting for enough failures to happen, and a classifier
trained that way is blind to any defect type absent from its training set.

So invert the problem. Model what **normal** looks like, in detail, and flag deviation.
Normal data is the one thing an inspection line has in abundance.

## The approach — PaDiM

The model is a bank of Gaussians, one per spatial position of the feature map.

1. **Frozen ResNet-18**, ImageNet weights, `eval()`, `requires_grad_(False)`. Activations
   from `layer1`/`layer2`/`layer3` are resampled onto a common 28×28 grid and
   concatenated → each image becomes 784 patch embeddings of 448 channels.
   Downsampling `layer1` (56→28) uses average pooling; upsampling `layer3` (14→28) uses
   bilinear interpolation. Point-sampling the high-resolution stage would alias it.
2. **Random channel subsample** to d=100, with the drawn indices stored in the artifact.
   The PaDiM authors show random selection matches PCA here at a fraction of the cost.
3. **Fit a Gaussian per position.** For each of the 784 positions independently, estimate
   μᵢ and Σᵢ over the training-normal images. That is the whole of training: a mean and
   a covariance. No gradient descent, no learning rate, no epochs, no early stopping —
   and therefore no opportunity to accidentally tune anything on the test set.
4. **Score by Mahalanobis distance** to that position's Gaussian. The 28×28 distance
   grid, blurred and upsampled, *is* the anomaly heatmap. Image score = its maximum
   (max, not mean: a small defect on an otherwise perfect part is still a defect, and
   averaging lets a large clean area dilute it away).

### Two implementation choices worth defending

**Cholesky factor, not the inverse covariance.** The artifact stores the lower-triangular
L where Σ = LLᵀ, and scoring does a triangular solve instead of multiplying by an
explicitly inverted matrix. With ~250 images estimating a 100×100 covariance, Σ is close
to rank-deficient; inverting it amplifies error, a triangular solve does not. Storing
only the lower triangle also halves the artifact.

**The 28×28 grid, not PaDiM's 56×56.** The paper models patches at `layer1` resolution.
At 56×56 that is 3136 positions × a 100×100 covariance each ≈ 64 MB per category, or
~970 MB for all fifteen — painful to move off a Kaggle session. At 28×28 it is
**16.2 MB per category** (measured, not estimated), 247 MB total. The cost is coarser
pixel localisation; image-level detection is essentially unaffected. Stated here rather
than buried, because it is a deliberate departure from the reference method.

### Why there is no Grad-CAM

Grad-CAM answers "which pixels drove *this class logit*". There is no class logit here —
no classifier, no supervised head, nothing to differentiate. The Mahalanobis distance
field is the model's own, native localisation signal, and because MVTec AD ships
pixel-level ground-truth masks it can be **validated quantitatively** (pixel AUROC)
rather than eyeballed. A measured heatmap beats an unmeasured saliency picture.

## Evaluation protocol

**Threshold calibration is the part that is easy to get quietly wrong.** 10% of the
defect-free training images are held out as a calibration split. The Gaussians are fitted
on the other 90%; the operating threshold is the 99th percentile of image scores on the
held-out 10%. So the threshold never sees the test set *and* never sees the images the
model was fitted on — scores on fitted images are optimistically low, and calibrating on
them would set the threshold too tight, trading away precision in a way the test set
would not reveal until deployment. This mirrors reality: at deployment you have normal
parts to calibrate against and nothing else.

Reported per category:

| Metric | What it tells you |
| --- | --- |
| Image AUROC | Does the score rank defects above normals? Threshold-free. |
| Image average precision | Same, under class imbalance. |
| Pixel AUROC | Does the heatmap land on the actual defect? Validated against ground-truth masks. |
| Precision / recall / F1 | The deployed decision, at the calibrated operating point. |
| Baseline image AUROC | See below. |

**The baseline is fair, not a strawman.** `GlobalMahalanobis` uses the identical backbone,
identical channel subsample and identical Mahalanobis machinery, and differs *only* in
average-pooling the 784 positions away before fitting. Any AUROC gap is therefore
attributable to spatial modelling and nothing else. Global deep-feature Mahalanobis is a
real anomaly-detection method that does genuinely well on texture categories.

Results are macro-averaged unweighted, and reported split by texture vs object — the two
groups fail differently, and a single average hides a method being strong on one and weak
on the other.

## Results

All 15 MVTec AD categories, one Kaggle T4 session. Regenerate with
`python scripts/report.py`; audit with `python scripts/report.py --check README.md`.

<!-- BEGIN RESULTS (generated by scripts/report.py -- do not hand-edit) -->

### Headline

| Metric | Value |
| --- | --- |
| Image AUROC (macro over categories) | 0.9376 |
| Image average precision | 0.9709 |
| Pixel AUROC | 0.9657 |
| Baseline image AUROC (global-pooled) | 0.6805 |
| AUROC gain from patch-level modelling | 0.2571 |
| Image AUROC, texture categories | 0.9708 |
| Image AUROC, object categories | 0.9210 |
| Precision at calibrated threshold | 0.9546 |
| Recall at calibrated threshold | 0.7128 |
| F1 at calibrated threshold | 0.7775 |
| Categories evaluated | 15 |
| Strongest / weakest category | `carpet` / `screw` |

### Per category

| Category | Type | Image AUROC | Image AP | Pixel AUROC | Baseline AUROC | Precision | Recall | F1 | Fit / Calib / Test |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `carpet` | texture | 0.9992 | 0.9998 | 0.9893 | 0.4173 | 0.967 | 1.000 | 0.983 | 252 / 28 / 117 |
| `bottle` | object | 0.9984 | 0.9995 | 0.9781 | 0.9841 | 0.984 | 0.984 | 0.984 | 188 / 21 / 83 |
| `leather` | texture | 0.9963 | 0.9988 | 0.9888 | 0.5183 | 0.893 | 1.000 | 0.944 | 221 / 24 / 124 |
| `metal_nut` | object | 0.9927 | 0.9983 | 0.9689 | 0.8021 | 0.989 | 0.946 | 0.967 | 198 / 22 / 115 |
| `toothbrush` | object | 0.9778 | 0.9906 | 0.9852 | 0.8194 | 0.909 | 1.000 | 0.952 | 54 / 6 / 42 |
| `wood` | texture | 0.9754 | 0.9924 | 0.9247 | 0.5421 | 0.894 | 0.983 | 0.937 | 222 / 25 / 79 |
| `transistor` | object | 0.9712 | 0.9562 | 0.9773 | 0.7625 | 0.964 | 0.675 | 0.794 | 192 / 21 / 100 |
| `tile` | texture | 0.9582 | 0.9829 | 0.9110 | 0.8633 | 0.983 | 0.702 | 0.819 | 207 / 23 / 117 |
| `zipper` | object | 0.9491 | 0.9804 | 0.9851 | 0.9525 | 0.987 | 0.655 | 0.788 | 216 / 24 / 151 |
| `grid` | texture | 0.9248 | 0.9719 | 0.9251 | 0.3208 | 1.000 | 0.456 | 0.627 | 238 / 26 / 78 |
| `hazelnut` | object | 0.9161 | 0.9305 | 0.9750 | 0.7786 | 0.932 | 0.586 | 0.719 | 352 / 39 / 110 |
| `cable` | object | 0.9108 | 0.9337 | 0.9665 | 0.7151 | 0.859 | 0.859 | 0.859 | 202 / 22 / 150 |
| `capsule` | object | 0.8923 | 0.9601 | 0.9840 | 0.6554 | 0.957 | 0.404 | 0.568 | 197 / 22 / 132 |
| `pill` | object | 0.8622 | 0.9738 | 0.9535 | 0.6839 | 1.000 | 0.206 | 0.341 | 240 / 27 / 167 |
| `screw` | object | 0.7397 | 0.8953 | 0.9728 | 0.3917 | 1.000 | 0.235 | 0.381 | 288 / 32 / 160 |

### Provenance

Produced by `visual_anomaly` 0.1.0 on 2026-08-04T02:36:48+00:00 (cuda, torch 2.10.0+cu128), backbone `resnet18`, layers ['layer1', 'layer2', 'layer3'], d=100, seed 42, threshold at the 99.0th percentile of held-out normal images.

<!-- END RESULTS -->

### What detection looks like

Input on the left, Mahalanobis anomaly map on the right. The white contour marks pixels
over the calibrated threshold — the same decision the API returns.

![bottle, contamination](artifacts/samples/bottle_contamination_0.png)

`bottle` (0.9984 AUROC): the contamination is isolated cleanly and nothing else on the
part registers.

![screw, manipulated front](artifacts/samples/screw_manipulated_front_0.png)

`screw` (0.7397 AUROC — the worst category): the bent tip *is* found, but the response is
faint and spatially tiny. That is the whole story of this category in one picture. The
image score is the map's maximum, so a weak peak scores close to a clean part and image
AUROC suffers, while pixel AUROC stays high at 0.9728 because the peak is in the right
place. Detection and localisation fail independently, and here only detection failed.

### Reading the table

**Patch-level modelling is doing the work.** The matched global-pooled baseline reaches
0.6805 macro AUROC against PaDiM's 0.9376 — a **+0.2571** gap from spatial modelling alone,
on identical features and an identical channel subsample. On `carpet` (0.4173) and `grid`
(0.3208) the baseline is *below chance*, which is the clearest possible illustration of
what pooling costs: average a homogeneous texture over all 784 positions and a scratch
contributes a vanishing fraction of the mean, so the pooled vector of a defective tile
looks like the pooled vector of a clean one.

**The operating point is conservative, and that is the most important caveat here.**
Precision 0.955 against recall 0.713: at the calibrated threshold the system raises very
few false alarms but misses roughly 29% of defects. The threshold-free AUROC of 0.9376
says the ranking signal is considerably stronger than the deployed decision exploits — the
gap is the price of setting the threshold at the 99th percentile of normal scores without
ever looking at a defect. `pill` is the extreme case: precision 1.000, recall 0.206. Every
part it flags really is defective; it stays silent about four fifths of the bad ones.
Anyone deploying this would lower `threshold_percentile` and accept more false alarms.
That is a one-line config change, but it must be made against *their* cost of a missed
defect versus a false stop, not tuned against this test set.

**`screw` is the honest failure** at 0.7397. PaDiM models each patch position
independently, which implicitly assumes objects are roughly aligned between images. Screws
are photographed at arbitrary rotations, so position *i* is not the same physical part of
the object across images and each position's Gaussian must cover every orientation —
becoming too permissive to discriminate. This is a structural limitation of the method,
not a tuning failure. Note its pixel AUROC is still 0.9728: when the model does fire, it
fires in the right place.

**Textures (0.9708) beat objects (0.9210)**, as expected — a texture has no canonical pose
to be misaligned by.

**On comparing to the published PaDiM numbers:** this repo does not quote them, because it
has not reproduced them. The paper uses a 56×56 grid and a larger backbone, and the honest
statement is that 0.9376 was obtained under the reduced-resolution configuration described
above — chosen deliberately to keep the artifact bundle at 247 MB instead of the ~970 MB
that a 56×56 grid would require at this storage format. Anyone wanting a like-for-like
comparison should set `grid_layer="layer1"` and re-run rather than trust a remembered
figure.

## Quick start

Requires Python 3.11+. No GPU needed for anything below.

```bash
git clone <this repo> && cd visual-anomaly-detection
python -m venv .venv
```

```bash
.venv/Scripts/python.exe -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
```

```bash
.venv/Scripts/python.exe -m pip install -e ".[dev,serve,ui]"
```

Run the tests — they use a synthetic image fixture, so they need neither the dataset nor
the fitted artifacts:

```bash
.venv/Scripts/python.exe -m pytest -q
```

Get the artifacts (247 MB) by running the Kaggle notebook — see
[docs/kaggle.md](docs/kaggle.md) — and unpack `artifacts.zip` into `artifacts/`. Then:

```bash
.venv/Scripts/python.exe -m uvicorn visual_anomaly.api.main:app --port 8000
```

```bash
.venv/Scripts/python.exe -m streamlit run src/visual_anomaly/frontend/app.py
```

The API serves on `:8000` (`/docs` for the OpenAPI UI), the demo on `:8501`.

```bash
curl -F "category=bottle" -F "file=@some_image.png" http://localhost:8000/predict
```

### Docker

```bash
docker compose up --build
```

`artifacts/` is bind-mounted read-only rather than copied into the image: it is 247 MB of
data produced by a separate process on a separate machine, and it changes independently
of the code. The serving image installs **CPU-only** torch wheels (the default PyPI wheel
pulls the entire CUDA runtime and turns a ~1 GB image into ~6 GB for a service that never
touches a GPU), and bakes the ImageNet weights in at build time so the container never
needs the internet at request time.

> Not yet verified on this machine — Docker is not installed here. The Dockerfiles are
> written but `docker compose build` has not been run. Do not claim it works until it has.

## Train / serve split

There is no local GPU, so the two halves run in different places and communicate only
through files:

| | Where | What |
| --- | --- | --- |
| **Fit** | Kaggle, GPU | `notebooks/kaggle_padim_train.ipynb` → `python -m visual_anomaly.train` over all 15 categories, ~25 min |
| **Serve** | Local, CPU | FastAPI + Streamlit load `model.npz` and score in milliseconds |

The notebook `pip install`s this repo, so fitting and serving provably run the same code
rather than two copies that drift.

The hand-off contract is enforced by a test: a fresh extractor plus the saved `model.npz`
— nothing else from the fitting session — must reproduce the exact AUROC, threshold and
recall recorded in `metrics.json`. If that drifts, every published number is
unverifiable, so it is checked rather than assumed.

```
artifacts/
    manifest.json          backbone, layers, d, seed, versions, timestamp
    metrics.json           every number the README quotes
    samples/*.png          input | heatmap overlay panels
    <category>/model.npz   mu, packed Cholesky, channel indices, threshold  (16.2 MB)
    <category>/baseline.npz
```

`model.npz` is plain numpy with `allow_pickle=False` — no pickle, no torch version
coupling, readable by anything. Loading refuses if the artifact's stored config disagrees
with the serving config on any field that changes what an embedding *means* (backbone,
layers, d, seed, crop size): mismatched Gaussians would produce plausible-looking scores
that are quietly meaningless.

## Layout

```
src/visual_anomaly/
    config.py              single source of truth; geometry computed, not hardcoded
    data/dataset.py        MVTec walker, mask pairing, fit/calibration split
    data/transforms.py     image AND mask preprocessing (same geometry, or pixel AUROC lies)
    features/extractor.py  frozen ResNet-18 + forward hooks -> (N, 784, 448)
    models/padim.py        fit / score / calibrate / save / load
    models/baseline.py     global-pooled Mahalanobis
    eval/                  metrics and per-category evaluation
    viz.py                 threshold-anchored heatmap colouring
    train.py               one entrypoint, identical locally and on Kaggle
    api/                   FastAPI service
    frontend/app.py        Streamlit demo (HTTP client of the API, not a back door)
scripts/download_data.py   fetch or verify MVTec
scripts/report.py          metrics.json -> markdown; --check audits the README
notebooks/                 the Kaggle fitting notebook
docs/kaggle.md             click-by-click hand-off instructions
```

## Testing

```bash
.venv/Scripts/python.exe -m pytest -q
```

Unit tests build a structurally exact miniature MVTec tree in a tmpdir and run against a
seeded random-weight backbone, so the suite is offline, GPU-free and fast. The synthetic
"normal" texture carries a spatial gradient rather than uniform noise — with uniform noise
every patch position's Gaussian would be identical and the tests could not distinguish
patch-level modelling from global modelling.

Tests that need real fitted artifacts **skip** rather than fail when `artifacts/` is
empty, so the suite is green before the Kaggle run and strictly more informative after it.

Notable behavioural coverage: defects must outscore normals; the heatmap must be hotter
inside the ground-truth mask than outside; L·Lᵀ must reconstruct the regularised sample
covariance; save→load must reproduce scores bit-for-bit; two extractors built the same way
must produce identical features (the property the whole train/serve split rests on).

## Dataset

[MVTec AD](https://www.mvtec.com/company/research/datasets/mvtec-ad) — 15 categories,
defect-free training splits, per-defect-type test splits with pixel-level masks.
Licensed **CC BY-NC-SA 4.0** (non-commercial research). No dataset images are committed to
this repository. `scripts/download_data.py --verify` checks a local copy; the Kaggle
notebook attaches a mirror as a notebook input and downloads nothing.

## References

Defard et al., *PaDiM: a Patch Distribution Modeling Framework for Anomaly Detection and
Localization* (2020). Bergmann et al., *MVTec AD — A Comprehensive Real-World Dataset for
Unsupervised Anomaly Detection* (CVPR 2019).
