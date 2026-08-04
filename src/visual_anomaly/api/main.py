"""FastAPI inference service.

    uvicorn visual_anomaly.api.main:app --port 8000

Starts whether or not artifacts are present: ``/health`` reports ``ready: false`` and
``/predict`` returns 503 with a pointer to the Kaggle doc. A service that refused to
boot without a 250 MB artifact bundle would be far more annoying to deploy.
"""

from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, File, Form, HTTPException, Request, UploadFile

from visual_anomaly import __version__
from visual_anomaly.api.schemas import (
    CategoriesResponse,
    CategoryInfo,
    HealthResponse,
    PredictionResponse,
)
from visual_anomaly.api.service import (
    AnomalyService,
    ArtifactsMissingError,
    UnknownCategoryError,
    artifacts_summary,
)


def get_service(request: Request) -> AnomalyService:
    service = getattr(request.app.state, "service", None)
    if service is None:  # pragma: no cover - lifespan always sets it
        raise HTTPException(status_code=503, detail="service not initialised")
    return service


@asynccontextmanager
async def lifespan(app_: FastAPI):
    """Own the service through a local handle, not a module global.

    Shutdown closes the instance this context created rather than whatever is
    currently parked on the app -- otherwise two overlapping clients (which is
    exactly what the test suite does) tear down each other's service.
    """
    service = AnomalyService()
    app_.state.service = service
    try:
        yield
    finally:
        service.close()
        if getattr(app_.state, "service", None) is service:
            app_.state.service = None


app = FastAPI(
    title="Visual Anomaly Detection",
    description=(
        "Unsupervised industrial defect detection. Models were fitted on defect-free "
        "images only; the decision threshold was calibrated on held-out normal images "
        "and never saw the test split."
    ),
    version=__version__,
    lifespan=lifespan,
)


@app.get("/health", response_model=HealthResponse)
def health(service: AnomalyService = Depends(get_service)) -> HealthResponse:
    summary = artifacts_summary(service.paths)
    categories = service.available_categories()
    return HealthResponse(
        status="ok" if categories else "no_artifacts",
        ready=bool(categories),
        device=str(service.device),
        n_categories=len(categories),
        artifacts_dir=summary["artifacts_dir"],
        has_metrics=summary["has_metrics"],
        version=__version__,
    )


@app.get("/categories", response_model=CategoriesResponse)
def categories(service: AnomalyService = Depends(get_service)) -> CategoriesResponse:
    names = service.available_categories()
    if not names:
        raise HTTPException(
            status_code=503,
            detail=f"no fitted models in {service.paths.artifacts_dir}; see docs/kaggle.md",
        )
    return CategoriesResponse(
        categories=[CategoryInfo(**service.category_info(name)) for name in names]
    )


@app.get("/metrics")
def metrics(service: AnomalyService = Depends(get_service)) -> dict:
    """The evaluation report exactly as the fitting run wrote it."""
    payload = service.metrics()
    if payload is None:
        raise HTTPException(status_code=404, detail="no metrics.json; see docs/kaggle.md")
    return payload


@app.post("/predict", response_model=PredictionResponse)
async def predict(
    category: str = Form(description="Product category, e.g. 'bottle'"),
    file: UploadFile = File(description="Image to inspect"),
    include_heatmap: bool = Form(default=True),
    service: AnomalyService = Depends(get_service),
) -> PredictionResponse:
    data = await file.read()
    if not data:
        raise HTTPException(status_code=400, detail="empty upload")

    try:
        result = service.predict_bytes(data, category, include_heatmap=include_heatmap)
    except ArtifactsMissingError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except UnknownCategoryError as exc:
        raise HTTPException(status_code=404, detail=str(exc).strip("\"'")) from exc
    except OSError as exc:
        raise HTTPException(status_code=400, detail=f"could not decode image: {exc}") from exc

    return PredictionResponse(**result)
