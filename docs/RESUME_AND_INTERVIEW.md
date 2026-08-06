# Resume bullets and interview preparation

## Provenance of every number below

All figures come from `artifacts/metrics.json`, written by a Kaggle T4 run on
2026-08-04 covering all 15 MVTec AD categories. Regenerate the tables with
`python scripts/report.py`; `python scripts/report.py --check README.md` fails if the
README ever quotes a number the metrics file does not contain. **Do not round up, and do
not quote the PaDiM paper's numbers as if they were yours.**

---

## Resume bullets

Pick two or three. The first is the strongest because it leads with the constraint, not
the technique.

> **Unsupervised visual defect detection (MVTec AD, 15 categories).** Built an industrial
> inspection system that trains on defect-free images only — no labelled defects —
> reaching **0.938 image AUROC** and **0.966 pixel AUROC** across all 15 categories.
> Modelled a per-patch-position Gaussian over frozen ResNet-18 features and scored by
> Mahalanobis distance; the operating threshold is calibrated on held-out normal images,
> never on test data.

> Quantified the value of spatial modelling by benchmarking against a matched
> global-pooled-feature baseline sharing the identical backbone and channel subsample:
> **+0.257 AUROC (0.938 vs 0.681)** attributable to patch-level modelling alone.

> Split training from serving across machines: fitting runs on a free Kaggle GPU, while a
> CPU-only FastAPI + Streamlit stack serves from 247 MB of exported numpy artifacts.
> 17 integration tests assert the shipped artifacts alone reproduce every published
> metric, so the results are verifiable from the repository.

> Halved artifact size and improved numerical stability by storing the Cholesky factor of
> each covariance rather than its inverse, scoring via triangular solve. 148 tests,
> including behavioural checks that the anomaly heatmap is hotter inside ground-truth
> defect masks than outside.

### If you have room for only one line

> Unsupervised industrial defect detection on MVTec AD (15 categories): 0.938 image AUROC
> and 0.966 pixel AUROC training on defect-free images only, +0.257 AUROC over a matched
> global-feature baseline. Kaggle-GPU fitting, CPU-only FastAPI/Streamlit serving, 148 tests.

## Numbers you must be able to defend on sight

| | |
| --- | --- |
| Image AUROC (macro, 15 categories) | **0.9376** |
| Pixel AUROC | **0.9657** |
| Global-pooled baseline AUROC | **0.6805** (gain **+0.2571**) |
| Precision / recall at the calibrated threshold | **0.955 / 0.713** |
| Best / worst category | `carpet` 0.9992 / `screw` 0.7397 |
| Texture vs object macro AUROC | 0.9708 / 0.9210 |

**Lead with the recall number yourself.** See the question on it below — volunteering a
known weakness reads as command of the result; being caught by it does not.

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

### "Your recall is only 0.71. Isn't that bad for safety inspection?"

**Raise this before they do.** At the calibrated threshold precision is 0.955 and recall is
0.713 — very few false alarms, but roughly 29% of defects slip through. The AUROC of 0.938
says the ranking signal is much stronger than that operating point exploits; the gap is
the price of setting the threshold at the 99th percentile of normal scores having never
seen a defect. `pill` is the extreme: precision 1.000, recall 0.206.

The fix is a one-line config change to `threshold_percentile` — but it has to be made
against a real cost ratio of missed defect versus false stop, and I refuse to tune it
against the test set, because then I would be reporting a number that does not transfer.
For a safety-critical line you would drop to the 90th percentile and staff the extra false
alarms. What I can honestly report is the threshold-free number and the protocol that
produced the threshold.

### "Which categories does it do badly on, and why?"

`screw`, at 0.7397 image AUROC — the worst of the fifteen. The defects are small and the
parts are photographed at arbitrary rotations, and PaDiM models each patch position
independently, which implicitly assumes objects are roughly aligned. When the object
rotates, position *i* is not the same physical part across images, so that position's
Gaussian has to cover every orientation and becomes too permissive to discriminate. A
structural limitation of the method, not a tuning failure. Worth adding: its *pixel* AUROC
is still 0.9728 — when it does fire, it fires in the right place.

### "How much did the patch-level modelling actually buy you?"

+0.2571 macro AUROC: 0.9376 against the global-pooled baseline's 0.6805, with identical
backbone, identical channel subsample, identical Mahalanobis machinery. The sharpest
evidence is `carpet` and `grid`, where the baseline scores 0.4173 and 0.3208 — *below
chance*. Average a homogeneous texture over all 784 positions and a scratch contributes a
vanishing fraction of the mean, so a defective tile's pooled vector looks like a clean
one's. Pooling does not merely lose the signal, it inverts it.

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

- The 28×28 patch grid is coarser than PaDiM's 56×56, so pixel localisation is
  correspondingly coarser, and 0.9376 was obtained under that reduced configuration.
  **Do not quote the paper's headline number from memory as a comparison** — this repo has
  not reproduced it, and citing a figure you have not verified is the exact failure mode
  the rest of the project is built to avoid. The defensible statement: "0.9376 at a 28×28
  grid, chosen to keep the bundle at 247 MB rather than the ~970 MB a 56×56 grid needs at
  this storage format; a like-for-like comparison means setting `grid_layer='layer1'` and
  re-running."
- `toothbrush` is calibrated on **6** images (54 fit / 6 calib), so its threshold is a
  weak percentile estimate — its 0.909 precision and 1.000 recall are the least reliable
  cells in the table. AUROC is threshold-free and unaffected. `n_calib_images` is in the
  metrics file per category; check it before quoting an F1.
- The MVTec test split is majority-defective, the opposite of a production line. Precision
  in the field would differ; AUROC is the transferable number.
- Docker: the images are written but were not built on the development machine.
  Do not claim "Dockerised and verified" until `docker compose up --build` has run.
