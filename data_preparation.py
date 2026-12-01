"""Agent A2 : téléchargement, validation et partitions reproductibles de MNIST."""

import json
from pathlib import Path

import numpy as np
from sklearn.model_selection import train_test_split
from torchvision.datasets import MNIST

from schemas import PreparationRequest


ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
ORIGINAL_SPLITS = DATA_DIR / "splits_seed42.npz"


def load_mnist_arrays(download: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """Retourne les 70 000 images dans l'ordre train torchvision puis test."""
    raw_dir = DATA_DIR / "mnist"
    train = MNIST(raw_dir, train=True, download=download)
    test = MNIST(raw_dir, train=False, download=download)
    images = np.concatenate((train.data.numpy(), test.data.numpy())).astype(np.float32) / 255.0
    labels = np.concatenate((train.targets.numpy(), test.targets.numpy())).astype(np.int64)
    return images, labels


def prepare_mnist(request: PreparationRequest) -> dict:
    images, labels = load_mnist_arrays()
    original = np.load(ORIGINAL_SPLITS)
    original_test = original["test"].astype(np.int64)

    if (
        request.seed == 42
        and abs(request.train_ratio - 0.70) <= 1e-12
        and abs(request.validation_ratio - 0.15) <= 1e-12
        and abs(request.test_ratio - 0.15) <= 1e-12
    ):
        split_path = ORIGINAL_SPLITS
        train_idx, validation_idx, test_idx = original["train"], original["validation"], original_test
        reused_original = True
    else:
        # Le test final gelé reste strictement identique : une autre taille le contaminerait.
        if abs(request.test_ratio - len(original_test) / len(labels)) > 1e-6:
            raise ValueError("Le ratio test doit rester 0.15 afin de préserver le test final original gelé.")
        available = np.setdiff1d(np.arange(len(labels)), original_test, assume_unique=False)
        relative_validation = request.validation_ratio / (request.train_ratio + request.validation_ratio)
        train_idx, validation_idx = train_test_split(
            available,
            test_size=relative_validation,
            random_state=request.seed,
            stratify=labels[available],
        )
        test_idx = original_test
        split_path = DATA_DIR / f"splits_{request.experiment_id}.npz"
        np.savez_compressed(split_path, train=train_idx, validation=validation_idx, test=test_idx)
        reused_original = False

    sets = [set(map(int, values)) for values in (train_idx, validation_idx, test_idx)]
    if sets[0] & sets[1] or sets[0] & sets[2] or sets[1] & sets[2]:
        raise RuntimeError("Chevauchement détecté entre les partitions.")
    if sum(map(len, sets)) != len(labels):
        raise RuntimeError("Les partitions ne couvrent pas exactement les 70 000 images.")

    manifest = {
        "status": "success",
        "agent": "A2",
        "experiment_id": request.experiment_id,
        "dataset": "MNIST",
        "total_images": len(labels),
        "train_ratio": request.train_ratio,
        "validation_ratio": request.validation_ratio,
        "test_ratio": request.test_ratio,
        "train_size": len(train_idx),
        "validation_size": len(validation_idx),
        "test_size": len(test_idx),
        "seed": request.seed,
        "normalize": request.normalize,
        "normalization": "pixels_divided_by_255_[0,1]",
        "stratified": True,
        "partitions_file": str(split_path.relative_to(ROOT)),
        "original_test_preserved": True,
        "reused_original_splits": reused_original,
        "overlap_count": 0,
    }
    if not reused_original:
        manifest_path = DATA_DIR / f"manifest_{request.experiment_id}.json"
        manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
        manifest["manifest_file"] = str(manifest_path.relative_to(ROOT))
    else:
        manifest["manifest_file"] = "data/manifest.json"
    return manifest
