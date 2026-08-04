# Resume bullets and interview preparation

## Before you use any of this

Every `<...>` placeholder below must be filled from `artifacts/metrics.json` after the
Kaggle run. Run `python scripts/report.py` and copy the numbers. **Do not estimate, do
not round up, do not quote the PaDiM paper's numbers as if they were yours.** An
interviewer who asks "how did you get that AUROC?" and hears anything other than "here is
the metrics file and the notebook that wrote it" has learned something bad about you.

---

## Resume bullets

Pick two or three. The first is the strongest because it leads with the constraint, not
the technique.

> **Unsupervised visual defect detection (MVTec AD, 15 categories).** Built an industrial
> inspection system that trains on defect-free images only — no labelled defects —
> reaching **\<macro_image_auroc\> image AUROC** and **\<macro_pixel_auroc\> pixel AUROC**
> across all 15 categories. Modelled a per-patch-position Gaussian over frozen ResNet-18
> features and scored by Mahalanobis distance; the operating threshold is calibrated on
> held-out normal images, never on test data.

> Quantified the value of spatial modelling by benchmarking against a matched
> global-pooled-feature baseline sharing the identical backbone and channel subsample:
> **+\<macro_auroc_gain_over_baseline\> AUROC** attributable to patch-level modelling alone.

> Split training from serving across machines: fitting runs on a free Kaggle GPU, while a
> CPU-only FastAPI + Streamlit + Docker stack serves from ~243 MB of exported numpy
> artifacts. A test asserts the saved artifacts alone reproduce the reported metrics
> exactly, so published numbers are reproducible from the repository.

> Halved artifact size and improved numerical stability by storing the Cholesky factor of
> each covariance rather than its inverse, scoring via triangular solve. 131 tests,
> including behavioural checks that the anomaly heatmap is hotter inside ground-truth
> defect masks than outside.

## Where this sits in the portfolio

Project 4 of 5. The distinct capability it demonstrates is **learning without labels** —
the other projects are all supervised. It also demonstrates working under a real compute
constraint (no local GPU) without letting that compromise the deliverable.

---

## Interview questions you should expect

### "Why not just train a CNN classifier on defects?"

Because the labels do not exist and, more importantly, a classifier only detects defect
types present in its training set. A line at 99% yield produces few defects and
occasionally novel ones — the failure mode you most need to catch is the one you have
never seen. Modelling normality catches deviation of any kind. There is a real cost: I
cannot tell you *what kind* of defect it is, only that the part is abnormal. For a
gate-and-route inspection station that is the right trade.

### "Walk me through what is actually learned."

Nothing is learned by gradient descent. The backbone is frozen ImageNet weights and never
updated. For each of the 784 patch positions I estimate a mean vector and a covariance
matrix over the training-normal images — closed form. Scoring is the Mahalanobis distance
from a new patch to that position's Gaussian. Per-position matters: position (3, 7) on a
bottle is always the neck, so "what belongs here" is a much tighter distribution than
"what belongs anywhere on a bottle".

### "With 250 images and 100 dimensions, isn't that covariance singular?"

Close to it — 250 samples for a 100×100 covariance is thin, which is why a 0.01·I ridge is
added before factorising. That is also why I store the Cholesky factor and score with a
triangular solve rather than inverting: inverting a near-singular matrix amplifies
estimation error, and the solve does not. It halves the artifact as a side effect.

### "Why 100 channels out of 448, and why random?"

The PaDiM authors found random channel selection matches PCA for this task at a fraction
of the cost, and the covariance cost is quadratic in d, so d directly sets the artifact
size. The seed and the drawn indices are stored in the artifact and reused at inference —
if inference re-drew them, it would be scoring against Gaussians fitted on different
channels and the numbers would be meaningless while still looking plausible.

### "Where is Grad-CAM?"

Grad-CAM needs a class logit to differentiate. There isn't one — no classifier, no
supervised head. The Mahalanobis distance field is the model's own localisation output,
and because MVTec ships pixel-level masks I validated it quantitatively as pixel AUROC
rather than showing a picture and asserting it looks right.

### "How did you pick the threshold?"

10% of the defect-free training images are held out. Gaussians are fitted on the other
90%; the threshold is the 99th percentile of scores on the held-out 10%. Two things it
never touches: the test set, and the images the model was fitted on. The second matters —
fitted images score optimistically low, so calibrating on them sets the threshold too
tight and silently trades precision away in a manner the test set will not expose until
you are in production. In deployment you only have normal parts to calibrate against, so
this is the protocol that actually transfers.

### "Which categories does it do badly on, and why?"

Read the per-category table — do not guess. `screw` is the classic hard one: the defects
are small, the parts are rotated arbitrarily between images, and PaDiM models each patch
position independently, which implicitly assumes objects are roughly aligned. When the
object rotates, position *i* is not the same physical part of the object across images, so
the per-position Gaussian has to cover every rotation and becomes too permissive. That is
a genuine limitation of the method, not a tuning failure.

### "How would you improve it?"

PatchCore replaces the per-position Gaussian with a coreset-subsampled memory bank and
kNN, which drops the alignment assumption and reports roughly 0.99 on MVTec. I chose not
to build it here: shipping PaDiM properly, with an honest baseline and a validated
heatmap, was worth more than a half-finished PatchCore. The next step for the rotation
problem specifically would be rotation augmentation of the fit set, or aligning parts
before embedding.

### "How do I know these numbers are real?"

`artifacts/metrics.json` is written by `visual_anomaly.train` and carries a manifest with
the package version, torch version, device and timestamp. The README is generated from it
by `scripts/report.py`, and `scripts/report.py --check README.md` fails if the README
contains a table number absent from the metrics file. A test loads the saved artifacts in
a fresh process and reproduces the recorded AUROC exactly.

---

## Things not to overclaim

- The 28×28 patch grid is coarser than PaDiM's 56×56. Pixel localisation is
  correspondingly coarser. Say so if pixel AUROC comes up.
- Thinly-calibrated categories: `toothbrush` has only 60 training images, so its threshold
  rests on ~6 calibration scores. AUROC is threshold-free and unaffected, but the
  precision/recall numbers for that category are a weaker estimate. `n_calib_images` is in
  the metrics file per category — check it before quoting an F1.
- The MVTec test split is majority-defective, the opposite of a production line. Precision
  in the field would differ; AUROC is the transferable number.
- Docker: the images are written but were not built on the development machine.
  Do not claim "Dockerised and verified" until `docker compose up --build` has run.
