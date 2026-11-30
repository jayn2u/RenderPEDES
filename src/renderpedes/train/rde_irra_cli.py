import argparse
from dataclasses import fields
from pathlib import Path

from .rde_irra_config import Config


BENCHMARKS = ("cuhk-pedes", "icfg-pedes", "rstpreid")


def command(args):
    names = {field.name for field in fields(Config)}
    config = Config(**{key: value for key, value in vars(args).items() if key in names})
    if config.run_dir is None:
        config.run_dir = Path("runs/rde_irra") / config.method
    config.val_datasets = tuple(config.val_datasets)
    config.test_datasets = tuple(config.test_datasets)
    from ..gen.guard import approval_exit_code
    from .tracking import resolve_wandb_mode

    refused = approval_exit_code(config.annotations, config.image_root)
    if refused is not None:
        return refused
    mode = resolve_wandb_mode(args.no_wandb, args.wandb)
    if config.resume == Path("last.pt"):
        config.resume = config.run_dir / "last.pt"
    from .rde_irra import train

    train(config, cli_args=vars(args), diag=args.diag_transfer, wandb_name=args.wandb_name, wandb_mode=mode)
    return 0


def add_arguments(parser, method):
    defaults = Config(method=method)
    parser.set_defaults(func=command, method=method)
    for name in ("annotations", "image_root", "data_root", "init_checkpoint"):
        parser.add_argument("--" + name.replace("_", "-"), type=Path, default=getattr(defaults, name))
    parser.add_argument("--run-dir", type=Path, default=Path("runs/rde_irra") / method)
    parser.add_argument("--resume", type=Path, nargs="?", const=Path("last.pt"))
    parser.add_argument("--device", default=defaults.device)
    parser.add_argument("--amp", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--ema", action="store_true")
    parser.add_argument("--grad-checkpointing", action="store_true")
    parser.add_argument("--no-wandb", action="store_true")
    parser.add_argument("--wandb", choices=("off", "required"))
    parser.add_argument("--wandb-group")
    parser.add_argument("--prereg", type=Path)
    parser.add_argument("--diagnostic-only", action="store_true", help="exclude all outputs from reported results")
    parser.add_argument("--diag-transfer", action="store_true")
    parser.add_argument("--wandb-name")
    parser.add_argument("--persona", choices=("both", "0", "1"), default=defaults.persona)
    parser.add_argument("--train-id-fraction", type=float, default=defaults.train_id_fraction)
    parser.add_argument("--train-id-seed", type=int, default=defaults.train_id_seed)
    parser.add_argument("--val-datasets", nargs="+", choices=(*BENCHMARKS, "synthetic"), required=True)
    parser.add_argument("--test-datasets", nargs="+", choices=BENCHMARKS, required=True)
    for name in ("workers", "epochs", "batch_size", "eval_batch_size", "seed", "max_steps_per_epoch", "train_limit", "eval_limit", "cmt_depth", "gmm_max_iter", "warmup_epochs", "early_stop_patience"):
        parser.add_argument("--" + name.replace("_", "-"), type=int, default=getattr(defaults, name))
    for name in ("ema_decay", "time_target", "lr", "weight_decay", "bias_lr_factor", "weight_decay_bias", "lr_factor", "warmup_factor", "target_lr", "select_ratio", "temperature", "id_loss_weight", "mlm_loss_weight", "gmm_tol", "gmm_reg_covar", "ccd_threshold"):
        parser.add_argument("--" + name.replace("_", "-"), type=float, default=getattr(defaults, name))
    parser.add_argument("--select-on", choices=("mean", *BENCHMARKS, "synthetic"), default="mean")
    parser.add_argument("--time-target-dataset", choices=(*BENCHMARKS, "synthetic"), required=True)
    parser.add_argument("--image-augmentation", choices=("method", "basic"), default=defaults.image_augmentation)
    parser.add_argument("--adam-eps", type=float, default=1e-8 if method == "cmadapter" else defaults.adam_eps)
    parser.add_argument("--log-every", type=int, default=defaults.log_every)
    parser.add_argument("--train-source-ratio")
    parser.add_argument("--train-num-samples", type=int)
    if method != "cmadapter":
        return
    parser.add_argument("--adapter-rank", type=int, default=defaults.adapter_rank)
    parser.add_argument("--hmer-weight", type=float, default=defaults.hmer_weight)
    parser.add_argument("--hmer-tau", type=float, default=defaults.hmer_tau)
    parser.add_argument("--hmer-p", choices=("batch", "featdim"), default=defaults.hmer_p)
    parser.add_argument("--label-smoothing", type=float, default=defaults.label_smoothing)
    parser.add_argument("--image-mask-ratio", type=float, default=defaults.image_mask_ratio)
    parser.add_argument("--init-adapters", type=Path)
    parser.add_argument("--train-dataset", choices=("synthetic", "cuhk-pedes"), default=defaults.train_dataset)
    parser.add_argument("--train-data-root", type=Path)
    parser.add_argument("--step0-eval", action="store_true")
