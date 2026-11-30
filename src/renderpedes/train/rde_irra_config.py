from dataclasses import dataclass
from pathlib import Path


@dataclass
class Config:
    diagnostic_only: bool = False
    annotations: Path = Path("out/randperson_reid_raw.json")
    image_root: Path = Path("datasets/RandPerson/imgs")
    run_dir: Path = Path("runs/rde_irra/rde")
    method: str = "rde"
    data_root: Path = Path("datasets/benchmarks")
    device: str = "cuda"
    workers: int = 4
    amp: bool = True
    ema: bool = False
    ema_decay: float = 0.999
    grad_checkpointing: bool = False
    init_checkpoint: Path | None = None
    resume: Path | None = None
    train_limit: int | None = None
    persona: str = "both"
    train_id_fraction: float = 1.0
    train_id_seed: int = 0
    eval_limit: int | None = None
    max_steps_per_epoch: int = 0
    epochs: int = 60
    batch_size: int = 64
    eval_batch_size: int = 128
    seed: int = 42
    select_on: str = "mean"
    early_stop_patience: int = 0
    time_target: float = 30.75
    time_target_dataset: str = ""
    lr: float = 1e-5
    weight_decay: float = 4e-5
    bias_lr_factor: float = 2.0
    weight_decay_bias: float = 0.0
    lr_factor: float = 5.0
    warmup_epochs: int = 5
    warmup_factor: float = 0.1
    target_lr: float = 0.0
    select_ratio: float = 0.3
    temperature: float = 0.02
    cmt_depth: int = 4
    id_loss_weight: float = 1.0
    mlm_loss_weight: float = 1.0
    gmm_max_iter: int = 10
    gmm_tol: float = 1e-2
    gmm_reg_covar: float = 5e-4
    ccd_threshold: float = 0.5
    adam_eps: float = 1e-3
    adapter_rank: int = 32
    hmer_weight: float = 0.3
    hmer_tau: float = 0.02
    hmer_p: str = "batch"
    label_smoothing: float = 0.0
    image_mask_ratio: float = 0.3
    image_augmentation: str = "method"
    init_adapters: Path | None = None
    train_dataset: str = "synthetic"
    train_data_root: Path | None = None
    val_datasets: tuple[str, ...] = ()
    test_datasets: tuple[str, ...] = ()
    step0_eval: bool = False
    log_every: int = 0
    train_source_ratio: str | None = None
    train_num_samples: int | None = None

    @property
    def size(self):
        return (384, 128)
