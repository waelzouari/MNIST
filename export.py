"""Agent A5 : agrégation sans modification des résultats scientifiques."""

import csv
import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from schemas import ExportRequest


ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
EXPORTS = ROOT / "exports"
EXPORTS.mkdir(exist_ok=True)


def all_experiments() -> list[dict]:
    original = json.loads((ROOT / "experiments.json").read_text())
    local = []
    for path in sorted(RESULTS.glob("*_history.json")):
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
    for path in sorted(RESULTS.glob("*_error.json")):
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
        "missing_historical_data": json.loads((ROOT / "experiments_registry_warnings.json").read_text()),
    }
    if request.include_inferences:
        inference_file = RESULTS / "local_inferences.json"
        payload["inferences"] = json.loads(inference_file.read_text()) if inference_file.exists() else []

    json_path = EXPORTS / f"{request.export_name}.json"
    csv_path = EXPORTS / f"{request.export_name}.csv"
    summary_path = EXPORTS / f"{request.export_name}_summary.json"
    json_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    pd.json_normalize(experiments, sep=".").to_csv(csv_path, index=False, quoting=csv.QUOTE_MINIMAL)
    summary = {
        "generated_at": timestamp,
        "scientific_experiments": sum(e.get("execution_type") != "local_demo_training" for e in experiments),
        "local_demo_experiments": sum(e.get("execution_type") == "local_demo_training" for e in experiments),
        "failed_or_interrupted": sum(str(e.get("status", "")).lower() in {"failed", "interrupted"} for e in experiments),
        "inference_count": len(payload.get("inferences", [])),
    }
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return {
        "status": "success", "agent": "A5", "experiment_count": len(experiments),
        "files": [str(p.relative_to(ROOT)) for p in (json_path, csv_path, summary_path)],
        "summary": summary,
        "source_action": request.source_action,
        "conversation_summary": request.conversation_summary,
        "training_result": request.training_result,
        "inference_result": request.inference_result,
    }
