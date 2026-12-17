"""Step 8.2: Training Pipeline Configuration for EXP-01 through EXP-08.

Defines reproducible, memory-conscious training configurations for all 8
independent experiments (2 CNN architectures x 4 class imbalance strategies)
reusing verified modules from src/models and src/training.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from src.models.architectures import SUPPORTED_MODELS, get_device
from src.training.configs import ExperimentConfig, set_global_seed
from src.training.imbalance import VALID_STRATEGIES

EXPERIMENT_SPECS: tuple[tuple[str, str, str, str], ...] = (
    ("EXP-01", "efficientnet_b0", "baseline", "EXP-01_efficientnet_b0_baseline"),
    ("EXP-02", "efficientnet_b0", "class_weighted_loss", "EXP-02_efficientnet_b0_class_weighted"),
    ("EXP-03", "efficientnet_b0", "weighted_random_sampling", "EXP-03_efficientnet_b0_weighted_sampling"),
    ("EXP-04", "efficientnet_b0", "focal_loss", "EXP-04_efficientnet_b0_focal_loss"),
    ("EXP-05", "resnet50", "baseline", "EXP-05_resnet50_baseline"),
    ("EXP-06", "resnet50", "class_weighted_loss", "EXP-06_resnet50_class_weighted"),
    ("EXP-07", "resnet50", "weighted_random_sampling", "EXP-07_resnet50_weighted_sampling"),
    ("EXP-08", "resnet50", "focal_loss", "EXP-08_resnet50_focal_loss"),
)


@dataclass(frozen=True)
class TrainingConfig:
    """Complete configuration for one independent training experiment."""

    experiment_id: str
    experiment_slug: str
    model_name: str
    imbalance_strategy: str
    image_size: int
    num_classes: int
    batch_size: int
    epochs: int
    optimizer_name: str
    learning_rate: float
    weight_decay: float
    scheduler_name: str
    scheduler_mode: str
    scheduler_monitor: str
    scheduler_factor: float
    scheduler_patience: int
    early_stopping_patience: int
    early_stopping_monitor: str
    focal_gamma: float
    seed: int
    num_workers: int
    device: str
    train_csv: Path
    val_csv: Path
    checkpoint_dir: Path
    log_dir: Path

    def __post_init__(self) -> None:
        if self.model_name not in SUPPORTED_MODELS:
            raise ValueError(f"Unsupported model: {self.model_name}")
        if self.imbalance_strategy not in VALID_STRATEGIES:
            raise ValueError(f"Unsupported strategy: {self.imbalance_strategy}")
        if "bcn20000" in str(self.train_csv).lower() or "bcn20000" in str(self.val_csv).lower():
            raise ValueError("BCN20000 must never be used for training or validation")

    def to_experiment_config(self) -> ExperimentConfig:
        """Convert to Step 7 ExperimentConfig for DataLoader and criterion setup."""
        return ExperimentConfig(
            model_name=self.model_name,
            strategy=self.imbalance_strategy,
            seed=self.seed,
            batch_size=self.batch_size,
            num_workers=self.num_workers,
            num_classes=self.num_classes,
            focal_gamma=self.focal_gamma,
        )

    def to_serializable_dict(self) -> dict[str, Any]:
        """Return JSON-friendly dictionary representation."""
        data = asdict(self)
        for key in ("train_csv", "val_csv", "checkpoint_dir", "log_dir"):
            data[key] = str(data[key])
        return data


def generate_all_training_configs(
    project_root: Path,
    batch_size: int = 16,
    epochs: int = 30,
    learning_rate: float = 1e-4,
    weight_decay: float = 1e-4,
    early_stopping_patience: int = 7,
    seed: int = 42,
    num_workers: int = 0,
    focal_gamma: float = 2.0,
) -> list[TrainingConfig]:
    """Generate independent configurations for all 8 research experiments."""
    set_global_seed(seed)
    device_str = str(get_device())
    splits_dir = project_root / "datasets" / "splits"
    train_csv = splits_dir / "ham10000_train.csv"
    val_csv = splits_dir / "ham10000_validation.csv"

    configs: list[TrainingConfig] = []
    for exp_id, model_name, strategy, slug in EXPERIMENT_SPECS:
        configs.append(
            TrainingConfig(
                experiment_id=exp_id,
                experiment_slug=slug,
                model_name=model_name,
                imbalance_strategy=strategy,
                image_size=224,
                num_classes=7,
                batch_size=batch_size,
                epochs=epochs,
                optimizer_name="AdamW",
                learning_rate=learning_rate,
                weight_decay=weight_decay,
                scheduler_name="ReduceLROnPlateau",
                scheduler_mode="max",
                scheduler_monitor="val_macro_f1",
                scheduler_factor=0.5,
                scheduler_patience=3,
                early_stopping_patience=early_stopping_patience,
                early_stopping_monitor="val_macro_f1",
                focal_gamma=focal_gamma,
                seed=seed,
                num_workers=num_workers,
                device=device_str,
                train_csv=train_csv,
                val_csv=val_csv,
                checkpoint_dir=project_root / "models" / model_name / slug,
                log_dir=project_root / "results" / "training" / slug,
            )
        )
    return configs


def ensure_output_directories(configs: list[TrainingConfig]) -> None:
    """Create checkpoint and training log directories without overwriting files."""
    for cfg in configs:
        cfg.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        cfg.log_dir.mkdir(parents=True, exist_ok=True)
