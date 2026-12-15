from typing import Literal

from pydantic import BaseModel, Field, model_validator


SupportedModelFamily = Literal[
    "traditional_ml",
    "encoder_transformer",
    "encoder_decoder",
    "decoder_llm_peft",
]

SupportedTask = Literal[
    "clinical_classification",
    "symptom_understanding",
    "medical_ner",
    "clinical_qa",
]


class TrainingConfig(BaseModel):
    """Validated training configuration independent of hard-coded paths or hardware."""

    experiment_code: str = Field(min_length=3, max_length=80, pattern=r"^[a-zA-Z0-9_-]+$")
    name: str = Field(min_length=3, max_length=200)
    model_identifier: str = Field(min_length=2, max_length=120)
    model_family: SupportedModelFamily
    model_architecture: str = Field(min_length=2, max_length=120)
    dataset_version_id: int = Field(ge=1)
    task_type: SupportedTask
    batch_size: int = Field(default=16, ge=1, le=512)
    learning_rate: float = Field(default=3e-5, gt=0.0, le=1.0)
    num_epochs: int = Field(default=5, ge=1, le=200)
    max_seq_length: int = Field(default=256, ge=32, le=4096)
    random_seed: int = Field(default=42, ge=0)
    optimizer: Literal["adamw", "adam", "sgd", "lbfgs"] = "adamw"
    scheduler: Literal["linear", "cosine", "constant", "none"] = "linear"
    checkpoint_strategy: Literal["epoch", "best_val_f1", "none"] = "best_val_f1"
    device: Literal["cpu", "cuda", "auto"] = "cpu"
    allowed_label_origins: list[str] = Field(
        default_factory=lambda: ["clinician_reviewed", "confirmed_diagnosis"]
    )
    include_synthetic: bool = False

    @model_validator(mode="after")
    def validate_hardware_compatibility(self) -> "TrainingConfig":
        if self.model_family == "decoder_llm_peft" and self.device == "cpu":
            raise ValueError(
                "decoder_llm_peft requires device='cuda' (cloud GPU) and cannot run on CPU-only local hardware."
            )
        if self.model_family == "encoder_transformer" and self.device == "cpu" and self.batch_size > 16:
            raise ValueError(
                "On CPU-only hardware, encoder_transformer batch_size must be <= 16 to stay within 16 GB RAM."
            )
        return self
