"""Agent A5 : agrégation sans modification des résultats scientifiques."""

import csv
import json
from datetime import datetime, timezone

import pandas as pd

from backend import EXPORTS_DIR, LOCAL_RESULTS_DIR, PROJECT_ROOT, SCIENTIFIC_RESULTS_DIR
from backend.schemas import ExportRequest


EXPORTS_DIR.mkdir(exist_ok=True)


def all_experiments() -> list[dict]:
    original = json.loads((SCIENTIFIC_RESULTS_DIR / "experiments.json").read_text())
    local = []
    for path in sorted(LOCAL_RESULTS_DIR.glob("*_history.json")):
        payload = json.loads(path.read_text())
        local.append({
            "experiment_id": payload["experiment_id"],
            "status": payload["status"],
            "stage": "LOCAL_DEMO",
            "framework": payload.get("framework", "PyTorch"),
            "execution_type": "local_demo_training",
            "best_epoch": payload.get("best_epoch"),
            "best_validation_loss": payload.get("best_validation_loss"),
            "duration_seconds": payload.get("duration_seconds"),
            "checkpoint": payload.get("checkpoint"),
            "history_file": payload.get("history_file"),
            "test_set_evaluated": False,
            "config": payload.get("parameters", {}),
            "validation_metrics": payload.get("validation_metrics", {}),
        })
    for path in sorted(LOCAL_RESULTS_DIR.glob("*_error.json")):
        payload = json.loads(path.read_text())
        local.append({**payload, "stage": "LOCAL_DEMO", "execution_type": "local_demo_training"})
    by_id = {}
    for experiment in [*original, *local]:
        key = experiment.get("experiment_id") or experiment.get("trial_id") or f"row-{len(by_id)}"
        by_id[str(key)] = experiment
    return list(by_id.values())


def export_results(request: ExportRequest) -> dict:
    experiments = all_experiments()
    timestamp = datetime.now(timezone.utc).isoformat()
    payload = {
        "status": "success", "agent": "A5", "generated_at": timestamp,
        "scientific_source_files": ["experiments.json", "experiments.csv"],
        "scientific_files_modified": False,
        "experiment_count": len(experiments), "experiments": experiments,
        "missing_historical_data": json.loads((SCIENTIFIC_RESULTS_DIR / "experiments_registry_warnings.json").read_text()),
    }
    if request.include_inferences:
        inference_file = LOCAL_RESULTS_DIR / "local_inferences.json"
        payload["inferences"] = json.loads(inference_file.read_text()) if inference_file.exists() else []

    json_path = EXPORTS_DIR / f"{request.export_name}.json"
    csv_path = EXPORTS_DIR / f"{request.export_name}.csv"
    summary_path = EXPORTS_DIR / f"{request.export_name}_summary.json"
    json_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    pd.json_normalize(experiments, sep=".").to_csv(csv_path, index=False, quoting=csv.QUOTE_MINIMAL)
    summary = {
        "generated_at": timestamp,
        "scientific_experiments": sum(e.get("execution_type") != "local_demo_training" for e in experiments),
        "local_demo_experiments": sum(e.get("execution_type") == "local_demo_training" for e in experiments),
        "failed_or_interrupted": sum(str(e.get("status", "")).lower() in {"failed", "interrupted"} for e in experiments),
        "inference_count": len(payload.get("inferences", [])),
    }
    if request.inference_result:
        summary["top2_predictions"] = [
            {
                "image_id": prediction["image_id"],
                "predicted_class": prediction["predicted_class"],
                "confidence": prediction["confidence"],
                "top2_class": prediction["top2_class"],
                "top2_probability": prediction["top2_probability"],
                "prediction_margin": prediction["prediction_margin"],
            }
            for prediction in request.inference_result.get("predictions", [])
            if "top2_class" in prediction
        ]
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return {
        "status": "success", "agent": "A5", "experiment_count": len(experiments),
        "files": [str(p.relative_to(PROJECT_ROOT)) for p in (json_path, csv_path, summary_path)],
        "summary": summary,
        "source_action": request.source_action,
        "conversation_summary": request.conversation_summary,
        "training_result": request.training_result,
        "inference_result": request.inference_result,
    }
