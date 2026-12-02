"""Backend FastAPI MNIST et chemins partagés du projet."""

from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = PROJECT_ROOT / "models"
SCIENTIFIC_RESULTS_DIR = PROJECT_ROOT / "scientific_results"
CHECKPOINTS_DIR = PROJECT_ROOT / "checkpoints"
LOCAL_RESULTS_DIR = PROJECT_ROOT / "results"
EXPORTS_DIR = PROJECT_ROOT / "exports"
