"""API minimale de consultation du modèle MNIST exporté.

Le démarrage charge uniquement le checkpoint existant en mémoire (CPU) : aucun
entraînement n'est déclenché par l'application ou par Docker.
"""

from contextlib import asynccontextmanager
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import time

import torch
from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse

from data_preparation import prepare_mnist
from export import all_experiments, export_results
from inference import evaluation_result, load_local_model, predict
from models import FinalAutoEncoderClassifier
from schemas import ExportRequest, PredictionRequest, PreparationRequest, TrainingRequest
from training import get_training_status, start_training


ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "final_model.pt"
METADATA_PATH = ROOT / "final_model_metadata.json"
METRICS_PATH = ROOT / "final_test_metrics.json"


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


@app.get("/scientific-results", tags=["Résultats"])
def scientific_results() -> dict[str, object]:
    """Expose en lecture seule les métriques scientifiques originales."""
    if not METRICS_PATH.exists():
        raise HTTPException(status_code=404, detail="final_test_metrics.json absent")
    return json.loads(METRICS_PATH.read_text(encoding="utf-8"))


@app.post("/a1/validate", tags=["A1 - Validation"])
def validate_request(request: PreparationRequest) -> dict:
    return {"status": "success", "agent": "A1", "validated": request.model_dump()}


@app.post("/a2/prepare", tags=["A2 - Données"])
def a2_prepare(request: PreparationRequest) -> dict:
    try:
        return prepare_mnist(request)
    except ValueError as exc:
        raise HTTPException(400, error_payload("INVALID_PARAMETERS", str(exc), "A2", request.experiment_id)) from exc
    except Exception as exc:
        raise HTTPException(500, error_payload("DATA_PREPARATION_FAILED", str(exc), "A2", request.experiment_id)) from exc


@app.post("/a3/train", status_code=202, tags=["A3 - Entraînement"])
def a3_train(request: TrainingRequest) -> dict:
    try:
        return start_training(request)
    except ValueError as exc:
        raise HTTPException(409, error_payload("DUPLICATE_EXPERIMENT", str(exc), "A3", request.experiment_id)) from exc
    except RuntimeError as exc:
        raise HTTPException(409, error_payload("TRAINING_BUSY", str(exc), "A3", request.experiment_id)) from exc


@app.post("/a3/train-sync", tags=["A3 - Entraînement"])
def a3_train_sync(request: TrainingRequest) -> dict:
    """Réutilise le moteur asynchrone et attend son résultat pour le workflow simple."""
    try:
        start_training(request)
    except ValueError as exc:
        raise HTTPException(409, error_payload("DUPLICATE_EXPERIMENT", str(exc), "A3", request.experiment_id)) from exc
    except RuntimeError as exc:
        raise HTTPException(409, error_payload("TRAINING_BUSY", str(exc), "A3", request.experiment_id)) from exc

    deadline = time.monotonic() + 1800
    while time.monotonic() < deadline:
        result = get_training_status(request.experiment_id)
        if result["status"] == "completed":
            return result
        if result["status"] in {"failed", "interrupted"}:
            raise HTTPException(
                500,
                error_payload("TRAINING_FAILED", result.get("message", "Entraînement interrompu."), "A3", request.experiment_id),
            )
        time.sleep(0.2)
    raise HTTPException(504, error_payload("TRAINING_TIMEOUT", "Délai maximal de 30 minutes dépassé.", "A3", request.experiment_id))


@app.get("/a3/status/{experiment_id}", tags=["A3 - Entraînement"])
def a3_status(experiment_id: str) -> dict:
    try:
        return get_training_status(experiment_id)
    except KeyError as exc:
        raise HTTPException(404, error_payload("UNKNOWN_EXPERIMENT", "Expérience inconnue.", "A3", experiment_id)) from exc


@app.post("/a4/predict", tags=["A4 - Inférence"])
def a4_predict(request: PredictionRequest) -> dict:
    try:
        if request.checkpoint:
            model, metadata = load_local_model(request)
        else:
            model, metadata = app.state.model, app.state.metadata
        return predict(model, metadata, request)
    except Exception as exc:
        raise HTTPException(500, error_payload("INFERENCE_FAILED", str(exc), "A4", request.experiment_id)) from exc


@app.get("/a4/evaluate", tags=["A4 - Évaluation"])
def a4_evaluate() -> dict:
    return evaluation_result()


@app.get("/a5/experiments", tags=["A5 - Export"])
def a5_experiments() -> dict:
    experiments = all_experiments()
    return {"status": "success", "agent": "A5", "count": len(experiments), "experiments": experiments}


@app.post("/a5/export", tags=["A5 - Export"])
def a5_export(request: ExportRequest) -> dict:
    try:
        return export_results(request)
    except Exception as exc:
        raise HTTPException(500, error_payload("EXPORT_FAILED", str(exc), "A5")) from exc


@app.get("/a5/download/{filename}", tags=["A5 - Export"])
def a5_download(filename: str):
    path = (ROOT / "exports" / filename).resolve()
    if path.parent != (ROOT / "exports").resolve() or not path.is_file():
        raise HTTPException(404, error_payload("FILE_NOT_FOUND", "Export introuvable.", "A5"))
    return FileResponse(path)
