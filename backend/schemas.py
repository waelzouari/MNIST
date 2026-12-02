"""Contrats JSON communs aux agents FastAPI et n8n."""

from typing import Literal

from pydantic import BaseModel, Field, model_validator


class PreparationRequest(BaseModel):
    experiment_id: str = Field(min_length=1, max_length=100, pattern=r"^[A-Za-z0-9_.-]+$")
    train_ratio: float = 0.70
    validation_ratio: float = 0.15
    test_ratio: float = 0.15
    seed: int = 42
    normalize: bool = True
    stratified: Literal[True] = True

    @model_validator(mode="after")
    def validate_ratios(self):
        ratios = (self.train_ratio, self.validation_ratio, self.test_ratio)
        if any(not 0 < value < 1 for value in ratios):
            raise ValueError("Chaque proportion doit être strictement comprise entre 0 et 1.")
        if abs(sum(ratios) - 1.0) > 1e-6:
            raise ValueError("La somme des proportions doit valoir 1 (tolérance 1e-6).")
        return self


class TrainingRequest(BaseModel):
    experiment_id: str = Field(min_length=1, max_length=100, pattern=r"^[A-Za-z0-9_.-]+$")
    partitions_file: str = "data/splits_seed42.npz"
    activation: Literal["Sigmoid", "Tanh", "ReLU", "LeakyReLU", "SiLU", "GELU", "SwiGLU"] = "Tanh"
    strategy: Literal["joint_training", "pretrain_finetune"] = "joint_training"
    optimizer: Literal["SGD", "SGD_momentum", "RMSProp", "Adam", "AdamW"] = "Adam"
    ae_type: Literal["standard", "sparse", "denoising"] = "standard"
    reconstruction_loss: Literal["BCE", "MSE"] = "BCE"
    learning_rate: float = Field(default=1e-3, ge=1e-5, le=1e-1)
    batch_size: Literal[32, 64, 128, 256] = 128
    max_epochs: int = Field(default=5, ge=1, le=50)
    patience: int = Field(default=7, ge=1, le=50)
    min_delta: float = Field(default=1e-4, gt=0)
    dropout: float = Field(default=0.0, ge=0.0, le=0.5)
    weight_decay: float = Field(default=0.0, ge=0.0, le=1e-2)
    gradient_clip: float | None = Field(default=None, ge=0.5, le=5.0)
    lambda_rec: float = Field(default=1.0, ge=0.25, le=2.0)
    lambda_cls: float = Field(default=1.0, ge=0.5, le=2.0)
    momentum: float = Field(default=0.9, ge=0.8, le=0.99)
    sparsity_lambda: float = Field(default=1e-3, ge=1e-5, le=1e-2)
    corruption_rate: float = Field(default=0.3, ge=0.1, le=0.4)
    seed: int = 42
    # Réservé aux tests techniques rapides; absent = partition complète.
    local_demo_max_samples: int | None = Field(default=None, ge=100, le=10000)

    @model_validator(mode="after")
    def validate_conditional_ranges(self):
        if self.weight_decay not in (0.0,) and self.weight_decay < 1e-6:
            raise ValueError("weight_decay activé doit être compris entre 1e-6 et 1e-2.")
        return self


class PredictionRequest(BaseModel):
    experiment_id: str = "FINAL_seed42_51cabcaa"
    image_ids: list[int] = Field(min_length=1, max_length=100)
    include_logits: bool = True
    include_reconstruction: bool = True
    checkpoint: str | None = None
    training_result: dict | None = None

    @model_validator(mode="after")
    def validate_ids(self):
        if any(index < 0 or index >= 70000 for index in self.image_ids):
            raise ValueError("Chaque image_id doit être compris entre 0 et 69999.")
        return self


class ExportRequest(BaseModel):
    export_name: str = Field(default="mnist_export", min_length=1, max_length=80, pattern=r"^[A-Za-z0-9_.-]+$")
    include_inferences: bool = True
    source_action: str | None = None
    conversation_summary: str | None = None
    training_result: dict | None = None
    inference_result: dict | None = None

