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
**16.2 MB per category** (measured, not estimated), ~243 MB total. The cost is coarser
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

> **Pending the Kaggle fitting run.** This section is intentionally empty. The moment a
> metric is written here that did not come from `artifacts/metrics.json`, the whole
> project stops being evidence of anything.
>
> After running `notebooks/kaggle_padim_train.ipynb` and unpacking `artifacts.zip`
> (see [docs/kaggle.md](docs/kaggle.md)):
>
> ```bash
> cd D:/Projects/visual-anomaly-detection && .venv/Scripts/python.exe scripts/report.py
> ```
>
> That prints the headline and per-category tables as markdown. Paste them here. Then
> `scripts/report.py --check README.md` verifies that every number in every table traces
> back to the metrics file.

<!-- BEGIN RESULTS (generated by scripts/report.py -- do not hand-edit) -->
<!-- END RESULTS -->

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

Get the artifacts (~243 MB) by running the Kaggle notebook — see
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

`artifacts/` is bind-mounted read-only rather than copied into the image: it is 243 MB of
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
