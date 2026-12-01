"""Agent A3 : entraînement PyTorch local, séquentiel et traçable."""

import json
import random
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import precision_recall_fscore_support
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from data_preparation import load_mnist_arrays
from models import AutoEncoderClassifier
from schemas import TrainingRequest


ROOT = Path(__file__).resolve().parent
CHECKPOINTS = ROOT / "checkpoints"
RESULTS = ROOT / "results"
CHECKPOINTS.mkdir(exist_ok=True)
RESULTS.mkdir(exist_ok=True)
TRAINING_JOBS: dict[str, dict] = {}
TRAINING_LOCK = threading.Lock()


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _optimizer(model, config: TrainingRequest):
    kwargs = {"lr": config.learning_rate, "weight_decay": config.weight_decay}
    if config.optimizer == "SGD":
        return torch.optim.SGD(model.parameters(), **kwargs)
    if config.optimizer == "SGD_momentum":
        return torch.optim.SGD(model.parameters(), momentum=config.momentum, **kwargs)
    if config.optimizer == "RMSProp":
        return torch.optim.RMSprop(model.parameters(), momentum=config.momentum, **kwargs)
    if config.optimizer == "AdamW":
        return torch.optim.AdamW(model.parameters(), **kwargs)
    return torch.optim.Adam(model.parameters(), **kwargs)


def _loader(images, labels, indices, batch_size, shuffle, seed, limit=None):
    selected = np.asarray(indices, dtype=np.int64)
    if limit:
        rng = np.random.default_rng(seed)
        selected = rng.choice(selected, min(limit, len(selected)), replace=False)
    dataset = TensorDataset(torch.from_numpy(images[selected]).float(), torch.from_numpy(labels[selected]).long())
    generator = torch.Generator().manual_seed(seed)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, generator=generator)


def _run_epoch(model, loader, optimizer, config, training, phase="joint"):
    model.train(training)
    totals = {"rec_loss": 0.0, "cls_loss": 0.0, "total_loss": 0.0, "gradient_norm": 0.0}
    predictions, targets = [], []
    rec_fn = nn.BCELoss() if config.reconstruction_loss == "BCE" else nn.MSELoss()
    batches = 0
    context = torch.enable_grad() if training else torch.inference_mode()
    with context:
        for images, labels in loader:
            clean = images.reshape(images.size(0), -1)
            inputs = clean
            if config.ae_type == "denoising" and training:
                inputs = clean * (torch.rand_like(clean) > config.corruption_rate)
            reconstruction, logits, latent = model(inputs)
            rec_loss = rec_fn(reconstruction, clean)
            cls_loss = nn.functional.cross_entropy(logits, labels)
            sparse_loss = latent.abs().mean() if config.ae_type == "sparse" else torch.tensor(0.0)
            if phase == "pretrain":
                total_loss = config.lambda_rec * rec_loss + config.sparsity_lambda * sparse_loss
            else:
                total_loss = config.lambda_rec * rec_loss + config.lambda_cls * cls_loss + config.sparsity_lambda * sparse_loss
            if training:
                optimizer.zero_grad()
                total_loss.backward()
                grad = model.encoder[0].weight.grad if hasattr(model.encoder[0], "weight") else model.encoder[0].projection.weight.grad
                totals["gradient_norm"] += float(grad.norm().item())
                if config.gradient_clip is not None:
                    nn.utils.clip_grad_norm_(model.parameters(), config.gradient_clip)
                optimizer.step()
            size = labels.size(0)
            for key, value in (("rec_loss", rec_loss), ("cls_loss", cls_loss), ("total_loss", total_loss)):
                totals[key] += float(value.item()) * size
            predictions.extend(logits.argmax(1).tolist())
            targets.extend(labels.tolist())
            batches += 1
    count = len(targets)
    precision, recall, f1, _ = precision_recall_fscore_support(targets, predictions, labels=list(range(10)), zero_division=0)
    return {
        **{key: value / count for key, value in totals.items() if key != "gradient_norm"},
        "gradient_norm": totals["gradient_norm"] / max(batches, 1),
        "accuracy": float(np.mean(np.asarray(predictions) == np.asarray(targets))),
        "macro_precision": float(precision.mean()),
        "macro_recall": float(recall.mean()),
        "macro_f1": float(f1.mean()),
        "per_class": {
            str(i): {"precision": float(precision[i]), "recall": float(recall[i]), "f1": float(f1[i])}
            for i in range(10)
        },
        "samples": count,
    }


def run_training(config: TrainingRequest) -> None:
    job = TRAINING_JOBS[config.experiment_id]
    started = time.perf_counter()
    try:
        with TRAINING_LOCK:
            job.update(status="running", started_at=_now())
            random.seed(config.seed); np.random.seed(config.seed); torch.manual_seed(config.seed)
            split_path = (ROOT / config.partitions_file).resolve()
            if ROOT not in split_path.parents or not split_path.exists():
                raise FileNotFoundError("Fichier de partitions absent ou hors du projet.")
            splits = np.load(split_path)
            images, labels = load_mnist_arrays()
            train_loader = _loader(images, labels, splits["train"], config.batch_size, True, config.seed, config.local_demo_max_samples)
            validation_limit = None if config.local_demo_max_samples is None else max(100, config.local_demo_max_samples // 4)
            validation_loader = _loader(images, labels, splits["validation"], config.batch_size, False, config.seed, validation_limit)
            model = AutoEncoderClassifier(config.activation, config.dropout)
            optimizer = _optimizer(model, config)
            checkpoint_path = CHECKPOINTS / f"{config.experiment_id}.pt"
            history, best_loss, best_epoch, stale = [], float("inf"), 0, 0

            # S2 effectue un court pré-entraînement reconstruction avant le fine-tuning.
            phases = [("pretrain", max(1, config.max_epochs // 2)), ("finetune", config.max_epochs)] if config.strategy == "pretrain_finetune" else [("joint", config.max_epochs)]
            global_epoch = 0
            for phase, epochs in phases:
                for _ in range(epochs):
                    global_epoch += 1
                    train_metrics = _run_epoch(model, train_loader, optimizer, config, True, phase)
                    validation_metrics = _run_epoch(model, validation_loader, optimizer, config, False, phase)
                    criterion = validation_metrics["rec_loss"] if phase == "pretrain" else validation_metrics["total_loss"]
                    history.append({"epoch": global_epoch, "phase": phase, "train": train_metrics, "validation": validation_metrics})
                    job.update(current_epoch=global_epoch, current_phase=phase, latest_validation=validation_metrics)
                    if criterion < best_loss - config.min_delta:
                        best_loss, best_epoch, stale = criterion, global_epoch, 0
                        torch.save(model.state_dict(), checkpoint_path)
                    else:
                        stale += 1
                    if stale >= config.patience:
                        break
                if phase == "pretrain":
                    # Le fine-tuning repart des meilleurs poids du pré-entraînement.
                    model.load_state_dict(torch.load(checkpoint_path, map_location="cpu", weights_only=True))
                    best_loss, stale = float("inf"), 0

            model.load_state_dict(torch.load(checkpoint_path, map_location="cpu", weights_only=True))
            final_validation = _run_epoch(model, validation_loader, optimizer, config, False)
            result = {
                "status": "completed", "agent": "A3", "experiment_id": config.experiment_id,
                "framework": "PyTorch", "execution_type": "local_demo_training",
                "parameters": config.model_dump(), "best_epoch": best_epoch,
                "best_validation_loss": best_loss, "history": history,
                "validation_metrics": final_validation,
                "duration_seconds": time.perf_counter() - started,
                "num_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
                "checkpoint": str(checkpoint_path.relative_to(ROOT)),
                "history_file": f"results/{config.experiment_id}_history.json",
                "test_set_used": False, "completed_at": _now(),
            }
            (RESULTS / f"{config.experiment_id}_history.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
            job.clear(); job.update(result)
    except Exception as exc:
        error = {"status": "failed", "error_code": "TRAINING_FAILED", "message": str(exc), "agent": "A3", "experiment_id": config.experiment_id, "timestamp": _now()}
        (RESULTS / f"{config.experiment_id}_error.json").write_text(json.dumps(error, indent=2), encoding="utf-8")
        job.clear(); job.update(error)


def start_training(config: TrainingRequest) -> dict:
    if config.experiment_id in TRAINING_JOBS:
        raise ValueError("Cet experiment_id existe déjà dans cette exécution.")
    if TRAINING_LOCK.locked():
        raise RuntimeError("Un seul entraînement simultané est autorisé.")
    TRAINING_JOBS[config.experiment_id] = {"status": "queued", "agent": "A3", "experiment_id": config.experiment_id, "created_at": _now()}
    threading.Thread(target=run_training, args=(config,), daemon=True).start()
    return TRAINING_JOBS[config.experiment_id]


def get_training_status(experiment_id: str) -> dict:
    if experiment_id in TRAINING_JOBS:
        return TRAINING_JOBS[experiment_id]
    for suffix in ("_history.json", "_error.json"):
        path = RESULTS / f"{experiment_id}{suffix}"
        if path.exists():
            return json.loads(path.read_text())
    raise KeyError(experiment_id)
