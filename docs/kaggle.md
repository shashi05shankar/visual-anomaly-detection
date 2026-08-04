# Running the fitting job on Kaggle

All model fitting happens on a free Kaggle GPU. The local repo never trains anything —
it loads the artifacts this run produces and serves them on CPU.

Nothing here is optional-but-nice: **no number reaches the README unless it came out of
`artifacts/metrics.json` written by this run.**

---

## 1. Push the repo

The notebook installs the package from GitHub so that fitting and serving provably run
the same code. Push first:

```bash
git push origin main
```

Then edit `REPO_URL` in the first code cell if your fork lives elsewhere. If the repo is
private, upload it as a Kaggle *Dataset* instead and point `REPO_DIR` at
`/kaggle/input/<your-dataset>`.

## 2. Create the notebook

1. <https://www.kaggle.com/code> → **New Notebook**.
2. **File → Import Notebook** → upload `notebooks/kaggle_padim_train.ipynb`.

## 3. Configure the session (all three matter)

| Setting | Value | Why |
| --- | --- | --- |
| **Accelerator** | GPU T4 x2 (or P100) | ~25 min instead of hours. Only one GPU is used. |
| **Internet** | **On** | Needed to clone the repo *and* to download the ImageNet ResNet-18 weights. With internet off the backbone falls back to random weights and every number is garbage. |
| **Input** | Add a MVTec AD dataset | `ipythonx/mvtec-ad` is a working mirror. The path is auto-detected. |

## 4. Run

**Run All.** The notebook fits `bottle` alone first as a smoke test — if that AUROC looks
wrong, stop there rather than spending 30 minutes on all fifteen.

`metrics.json` is rewritten after *every* category, so a session that dies at category 12
still leaves usable results for the first 11.

## 5. Bring the artifacts home

The last cell zips everything into `/kaggle/working/artifacts.zip` (~250 MB).

1. Right panel → **Output** → download `artifacts.zip`.
2. Extract it so the tree lands exactly like this:

```
D:\Projects\visual-anomaly-detection\artifacts\
    manifest.json
    metrics.json
    samples\...png
    bottle\model.npz
    bottle\baseline.npz
    cable\model.npz
    ...
```

```powershell
Expand-Archive artifacts.zip -DestinationPath D:\Projects\visual-anomaly-detection\artifacts
```

3. Verify — the integration tests that were skipping will now run:

```bash
cd D:/Projects/visual-anomaly-detection && .venv/Scripts/python.exe -m pytest -q
```

## 6. Fill in the README

```bash
cd D:/Projects/visual-anomaly-detection && .venv/Scripts/python.exe scripts/report.py
```

This reads `artifacts/metrics.json` and prints the results tables as markdown. Paste them
into `README.md` under **Results**. Do not type a number by hand — that is the one rule
this project does not bend.

---

## Troubleshooting

**`MVTec AD not found under /kaggle/input`** — the dataset was not attached, or the mirror
has a layout with no `bottle/train/good`. Attach a different mirror.

**Downloading the ResNet-18 weights fails** — Internet is off. Turn it on and restart the
session; do not proceed with random weights.

**Session runs out of memory** — lower `batch_size`:
`va_train.run(categories, config=replace(CONFIG, batch_size=16), ...)`.

**A category reports `pixel_auroc: null`** — that mirror ships without `ground_truth/`
masks. Image-level metrics are unaffected; the README should say which categories lack
pixel numbers rather than quietly averaging over fewer of them.
