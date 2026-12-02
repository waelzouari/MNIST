"""Agent A4 : inférence réelle avec le modèle final gelé."""

import json
import time

import torch

from backend import CHECKPOINTS_DIR, LOCAL_RESULTS_DIR, PROJECT_ROOT, SCIENTIFIC_RESULTS_DIR
from backend.data_preparation import load_mnist_arrays
from backend.models import AutoEncoderClassifier
from backend.schemas import PredictionRequest


INFERENCE_LOG = LOCAL_RESULTS_DIR / "local_inferences.json"


def load_local_model(request: PredictionRequest) -> tuple[torch.nn.Module, dict]:
    """Charge uniquement un checkpoint local déclaré dans le dossier checkpoints."""
    checkpoint_path = (PROJECT_ROOT / str(request.checkpoint)).resolve()
    checkpoints_dir = CHECKPOINTS_DIR.resolve()
    if checkpoint_path.parent != checkpoints_dir or not checkpoint_path.is_file():
        raise FileNotFoundError("Checkpoint local absent ou chemin non autorisé.")
    history_path = LOCAL_RESULTS_DIR / f"{request.experiment_id}_history.json"
    if not history_path.is_file():
        raise FileNotFoundError("Historique local nécessaire pour reconstruire le modèle.")
    history = json.loads(history_path.read_text(encoding="utf-8"))
    config = history["parameters"]
    model = AutoEncoderClassifier(config["activation"], config.get("dropout", 0.0))
    model.load_state_dict(torch.load(checkpoint_path, map_location="cpu", weights_only=True))
    model.eval()
    metadata = {
        "model_version": f"LOCAL_DEMO_{request.experiment_id}",
        "experiment_id": request.experiment_id,
    }
    return model, metadata


def predict(model, metadata: dict, request: PredictionRequest) -> dict:
    images, labels = load_mnist_arrays()
    outputs = []
    model.eval()
    for image_id in request.image_ids:
        tensor = torch.from_numpy(images[image_id]).float().unsqueeze(0)
        started = time.perf_counter()
        with torch.inference_mode():
            reconstruction, logits, latent = model(tensor)
            probabilities = torch.softmax(logits, dim=1)[0]
        elapsed = (time.perf_counter() - started) * 1000
        predicted = int(probabilities.argmax().item())

        top2_class = max(
            (i for i in range(len(probabilities)) if i != predicted),
            key=lambda i: probabilities[i].item(),
        )
        top2_probability = float(probabilities[top2_class].item())
        prediction_margin = float(probabilities[predicted].item()) - top2_probability
        item = {
            "status": "success",
            "experiment_id": request.experiment_id,
            "image_id": image_id,
            "true_label": int(labels[image_id]),
            "predicted_class": predicted,
            "confidence": float(probabilities[predicted].item()),
            "top2_class": top2_class,
            "top2_probability": top2_probability,
            "prediction_margin": prediction_margin,
            "probabilities": probabilities.tolist(),
            "latent_vector": latent[0].tolist(),
            "model_version": metadata["model_version"],
            "inference_time_ms": elapsed,
        }
        if request.include_logits:
            item["logits"] = logits[0].tolist()
        if request.include_reconstruction:
            item["reconstruction"] = reconstruction[0].tolist()
        if len(item["probabilities"]) != 10 or abs(sum(item["probabilities"]) - 1) > 1e-5:
            raise RuntimeError("Sortie Softmax invalide.")
        if len(item["latent_vector"]) != 64:
            raise RuntimeError("Dimension latente invalide.")
        outputs.append(item)

    existing = json.loads(INFERENCE_LOG.read_text()) if INFERENCE_LOG.exists() else []
    existing.extend(outputs)
    INFERENCE_LOG.parent.mkdir(exist_ok=True)
    INFERENCE_LOG.write_text(json.dumps(existing, indent=2), encoding="utf-8")
    summary = "; ".join(
        f"image {item['image_id']}: vraie classe {item['true_label']}, "
        f"prédiction {item['predicted_class']}, probabilités "
        f"[{', '.join(f'{value:.6f}' for value in item['probabilities'])}]"
        for item in outputs
    )
    response = {"status": "success", "agent": "A4", "count": len(outputs), "predictions": outputs}
    if request.training_result is not None:
        response["training_result"] = request.training_result
    response["export"] = {
        "export_name": f"n8n_{int(time.time() * 1000)}",
        "include_inferences": True,
        "source_action": "train" if request.training_result is not None else "predict",
        "conversation_summary": summary,
        "training_result": request.training_result,
        "inference_result": {"count": len(outputs), "predictions": outputs},
    }
    return response


def evaluation_result() -> dict:
    metrics = json.loads((SCIENTIFIC_RESULTS_DIR / "final_test_metrics.json").read_text())
    return {
        "status": "success",
        "agent": "A4",
        "provenance": "Évaluation finale originale exécutée dans Google Colab après gel des choix.",
        "recomputed": False,
        "test_set_reused": False,
        "metrics": metrics,
    }
