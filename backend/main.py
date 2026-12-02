"""API minimale de consultation du modèle MNIST exporté.

Le démarrage charge uniquement le checkpoint existant en mémoire (CPU) : aucun
entraînement n'est déclenché par l'application ou par Docker.
"""

from contextlib import asynccontextmanager
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

import torch
from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse

from backend import EXPORTS_DIR, MODELS_DIR
from backend.data_preparation import prepare_mnist
from backend.export import all_experiments, export_results
from backend.inference import evaluation_result, load_local_model, predict
from backend.models import FinalAutoEncoderClassifier
from backend.schemas import ExportRequest, PredictionRequest, PreparationRequest, TrainingRequest
from backend.training import run_training


MODEL_PATH = MODELS_DIR / "final_model.pt"
METADATA_PATH = MODELS_DIR / "final_model_metadata.json"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


@asynccontextmanager
async def lifespan(app: FastAPI):
    metadata = json.loads(METADATA_PATH.read_text(encoding="utf-8"))
    expected_hash = metadata["checkpoint_sha256"]
    actual_hash = sha256(MODEL_PATH)
    if actual_hash != expected_hash:
        raise RuntimeError("Le checksum de final_model.pt ne correspond pas aux métadonnées.")

    model = FinalAutoEncoderClassifier()
    checkpoint = torch.load(MODEL_PATH, map_location="cpu", weights_only=True)
    state_dict = checkpoint.get("model_state_dict", checkpoint) if isinstance(checkpoint, dict) else checkpoint
    model.load_state_dict(state_dict)
    model.eval()
    app.state.model = model
    app.state.metadata = metadata
    yield


app = FastAPI(
    title="MNIST AutoEncoder + Classifier API",
    version="1.0.0",
    lifespan=lifespan,
    openapi_tags=[
        {"name": "Système", "description": "État du backend et documentation."},
        {"name": "A2 - Préparation des données", "description": "Préparation reproductible de MNIST."},
        {"name": "A3 - Entraînement", "description": "Entraînement PyTorch local synchrone."},
        {"name": "A4 - Inférence et évaluation", "description": "Inférence et lecture des métriques Colab gelées."},
        {"name": "A5 - Agrégation et export", "description": "Agrégation, export et téléchargement."},
    ],
)


def error_payload(code: str, message: str, agent: str, experiment_id: str | None = None) -> dict:
    return {
        "status": "error", "error_code": code, "message": message,
        "agent": agent, "experiment_id": experiment_id,
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }


@app.exception_handler(RequestValidationError)
async def validation_error(_: Request, exc: RequestValidationError):
    return JSONResponse(
        status_code=422,
        content=error_payload("INVALID_PARAMETERS", "; ".join(error["msg"] for error in exc.errors()), "A1"),
    )


@app.exception_handler(HTTPException)
async def http_error(_: Request, exc: HTTPException):
    detail = exc.detail if isinstance(exc.detail, dict) else error_payload("HTTP_ERROR", str(exc.detail), "API")
    return JSONResponse(status_code=exc.status_code, content=detail)


@app.get("/", tags=["Système"])
def root() -> dict[str, str]:
    return {
        "message": "Backend MNIST opérationnel",
        "health": "/health",
        "documentation": "/docs",
    }


@app.get("/health", tags=["Système"])
def health() -> dict[str, object]:
    """Healthcheck léger utilisé par Docker Compose et n8n."""
    return {
        "status": "healthy",
        "model_loaded": hasattr(app.state, "model"),
        "device": "cpu",
        "model_version": app.state.metadata["model_version"],
    }


@app.post("/a2/prepare", tags=["A2 - Préparation des données"])
def a2_prepare(request: PreparationRequest) -> dict:
    try:
        return prepare_mnist(request)
    except ValueError as exc:
        raise HTTPException(400, error_payload("INVALID_PARAMETERS", str(exc), "A2", request.experiment_id)) from exc
    except Exception as exc:
        raise HTTPException(500, error_payload("DATA_PREPARATION_FAILED", str(exc), "A2", request.experiment_id)) from exc


@app.post("/a3/train-sync", tags=["A3 - Entraînement"])
def a3_train_sync(request: TrainingRequest) -> dict:
    """Exécute l'entraînement PyTorch local de façon synchrone."""
    try:
        return run_training(request)
    except ValueError as exc:
        if str(exc) == "Cet experiment_id existe déjà.":
            raise HTTPException(409, error_payload("DUPLICATE_EXPERIMENT", str(exc), "A3", request.experiment_id)) from exc
        raise HTTPException(500, error_payload("TRAINING_FAILED", str(exc), "A3", request.experiment_id)) from exc
    except RuntimeError as exc:
        if str(exc) == "Un seul entraînement simultané est autorisé.":
            raise HTTPException(409, error_payload("TRAINING_BUSY", str(exc), "A3", request.experiment_id)) from exc
        raise HTTPException(500, error_payload("TRAINING_FAILED", str(exc), "A3", request.experiment_id)) from exc
    except Exception as exc:
        raise HTTPException(500, error_payload("TRAINING_FAILED", str(exc), "A3", request.experiment_id)) from exc


@app.post("/a4/predict", tags=["A4 - Inférence et évaluation"])
def a4_predict(request: PredictionRequest) -> dict:
    try:
        if request.checkpoint:
            model, metadata = load_local_model(request)
        else:
            model, metadata = app.state.model, app.state.metadata
        return predict(model, metadata, request)
    except Exception as exc:
        raise HTTPException(500, error_payload("INFERENCE_FAILED", str(exc), "A4", request.experiment_id)) from exc


@app.get("/a4/evaluate", tags=["A4 - Inférence et évaluation"])
def a4_evaluate() -> dict:
    return evaluation_result()


@app.get("/a5/experiments", tags=["A5 - Agrégation et export"])
def a5_experiments() -> dict:
    experiments = all_experiments()
    return {"status": "success", "agent": "A5", "count": len(experiments), "experiments": experiments}


@app.post("/a5/export", tags=["A5 - Agrégation et export"])
def a5_export(request: ExportRequest) -> dict:
    try:
        return export_results(request)
    except Exception as exc:
        raise HTTPException(500, error_payload("EXPORT_FAILED", str(exc), "A5")) from exc


@app.get("/a5/download/{filename}", tags=["A5 - Agrégation et export"])
def a5_download(filename: str):
    path = (EXPORTS_DIR / filename).resolve()
    if path.parent != EXPORTS_DIR.resolve() or not path.is_file():
        raise HTTPException(404, error_payload("FILE_NOT_FOUND", "Export introuvable.", "A5"))
    return FileResponse(path)
