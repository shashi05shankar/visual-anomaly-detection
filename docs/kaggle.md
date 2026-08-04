# Running the fitting job on Kaggle

All model fitting happens on a free Kaggle GPU. The local repo never trains anything —
it loads the artifacts this run produces and serves them on CPU.

Nothing here is optional-but-nice: **no number reaches the README unless it came out of
`artifacts/metrics.json` written by this run.**

---

## 1. Get the code where Kaggle can reach it

The notebook installs this package rather than pasting its code, so the fitting run and
the local serving stack provably execute the same source. The install cell tries two
routes in order and needs no configuration either way.

**Route A — public repo.** Push, and you are done:

```bash
git push origin main
```

Edit `REPO_URL` in the first code cell only if your fork lives elsewhere.

**Route B — private repo.** `git clone` inside Kaggle has no credentials, so it will fail
and the notebook falls back to finding the repo among the attached datasets. To set that
up: zip the repo (exclude `.venv/`, `artifacts/`, `data/`), then **Add Input → Datasets →
Upload** it and attach it. The cell locates it by searching `/kaggle/input` for this
project's `pyproject.toml`, copies it out of the read-only input mount, and installs it.

> Check which case you are in: `git ls-remote --heads origin` succeeding while
> `https://github.com/<user>/<repo>` returns 404 in a logged-out browser means the repo is
> **private** — GitHub returns 404 rather than 403 for private repos.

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
