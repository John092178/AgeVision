"""Two-phase training pipeline (frozen head warmup + fine-tuning) with AMP and logging."""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from agedet.data.dataset import UTKFaceDataset
from agedet.data.transforms import get_transforms
from agedet.models.cnn import AgeEstimatorCNN, build_model
from agedet.models.losses import build_loss
from agedet.training.callbacks import CSVLogger, EarlyStopping, ModelCheckpoint
from agedet.utils.config import get_project_root, load_config, resolve_path
from agedet.utils.metrics import compute_regression_metrics
from agedet.utils.seed import set_seed


def _create_dataloaders(
    config: dict[str, Any],
    max_samples: int | None = None,
) -> tuple[DataLoader, DataLoader]:
    root = get_project_root()
    data_cfg = config["data"]
    train_cfg = config["training"]
    splits_dir = resolve_path(data_cfg["splits_dir"], root=root)

    batch_size = int(train_cfg.get("batch_size", 32))
    num_workers = int(data_cfg.get("num_workers", 2))
    pin_memory = torch.cuda.is_available()

    train_ds = UTKFaceDataset(
        csv_path=splits_dir / "train.csv",
        transform=get_transforms(config, "train"),
        root=root,
        max_samples=max_samples,
    )
    val_max = min(max_samples, 200) if max_samples is not None else None
    val_ds = UTKFaceDataset(
        csv_path=splits_dir / "val.csv",
        transform=get_transforms(config, "val"),
        root=root,
        max_samples=val_max,
    )

    loader_kwargs: dict[str, Any] = {
        "batch_size": batch_size,
        "num_workers": num_workers,
        "pin_memory": pin_memory,
    }
    if num_workers > 0:
        loader_kwargs["persistent_workers"] = True

    train_loader = DataLoader(train_ds, shuffle=True, **loader_kwargs)
    val_loader = DataLoader(val_ds, shuffle=False, **loader_kwargs)
    return train_loader, val_loader


def _run_epoch(
    model: AgeEstimatorCNN,
    loader: DataLoader,
    criterion: torch.nn.Module,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None,
    scaler: torch.amp.GradScaler | None,
    use_amp: bool,
    desc: str,
) -> tuple[float, dict[str, float]]:
    is_train = optimizer is not None
    model.train(is_train)

    total_loss = 0.0
    total_samples = 0
    all_targets: list[np.ndarray] = []
    all_preds: list[np.ndarray] = []

    context = torch.enable_grad() if is_train else torch.no_grad()
    with context:
        for images, ages, _ in tqdm(loader, desc=desc, leave=False):
            images = images.to(device, non_blocking=True)
            ages = ages.to(device, non_blocking=True)

            if is_train:
                optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                outputs = model(images)
                loss = criterion(outputs, ages)

            if is_train:
                assert optimizer is not None
                if scaler is not None and use_amp:
                    scaler.scale(loss).backward()
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    optimizer.step()

            batch_size = images.size(0)
            total_loss += float(loss.item()) * batch_size
            total_samples += batch_size

            pred_ages = model.output_to_age(outputs.detach()).float().cpu().numpy()
            all_preds.append(pred_ages)
            all_targets.append(ages.detach().float().cpu().numpy())

    avg_loss = total_loss / max(1, total_samples)
    y_true = np.concatenate(all_targets)
    y_pred = np.concatenate(all_preds)
    metrics = compute_regression_metrics(y_true, y_pred)
    return avg_loss, metrics


def _save_last_checkpoint(
    path: Path,
    epoch: int,
    phase: str,
    model: AgeEstimatorCNN,
    optimizer: torch.optim.Optimizer,
    scheduler: Any,
    scaler: torch.amp.GradScaler | None,
    early_stopper: EarlyStopping,
    checkpoint: ModelCheckpoint,
    config: dict[str, Any],
    train_metrics: dict[str, float],
    val_metrics: dict[str, float],
    use_amp: bool,
) -> None:
    """Persist full training state every epoch so an interrupted run can resume."""
    torch.save(
        {
            "epoch": int(epoch),
            "phase": phase,
            "best_epoch": checkpoint.best_epoch,
            "best_metric": checkpoint.best_value,
            "metrics": val_metrics,
            "train_metrics": train_metrics,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "scaler_state_dict": scaler.state_dict() if scaler is not None else None,
            "early_stopping_state": early_stopper.state_dict(),
            "checkpoint_state": checkpoint.state_dict(),
            "use_amp": use_amp,
            "config": config,
        },
        path,
    )


def train_model(
    config: dict[str, Any],
    max_samples: int | None = None,
    epochs_override: int | None = None,
    freeze_epochs_override: int | None = None,
    experiment_suffix: str = "",
    resume: str | Path | None = None,
) -> Path:
    """Train a CNN age estimator with freeze/unfreeze phases and return best checkpoint path."""
    root = get_project_root()
    seed = int(config.get("seed", 42))
    set_seed(seed)

    train_cfg = config["training"]
    out_cfg = config["output"]

    exp_name = str(config.get("experiment_name", f"{config['model']['backbone']}_{config['model']['head_type']}"))
    if experiment_suffix:
        exp_name = f"{exp_name}{experiment_suffix}"

    total_epochs = int(epochs_override if epochs_override is not None else train_cfg.get("epochs", 25))
    freeze_epochs = int(
        freeze_epochs_override
        if freeze_epochs_override is not None
        else train_cfg.get("freeze_epochs", 5)
    )
    freeze_epochs = max(0, min(freeze_epochs, total_epochs))

    lr_head = float(train_cfg.get("lr", 3e-4))
    lr_finetune = float(train_cfg.get("finetune_lr", lr_head * 0.3))
    weight_decay = float(train_cfg.get("weight_decay", 1e-4))
    patience = int(train_cfg.get("patience", 6))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = bool(train_cfg.get("amp", True)) and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda") if use_amp else None

    train_loader, val_loader = _create_dataloaders(config, max_samples=max_samples)
    model = build_model(config).to(device)
    criterion = build_loss(config).to(device)

    ckpt_path = resolve_path(out_cfg["checkpoints_dir"], root=root) / f"{exp_name}_best.pt"
    last_ckpt_path = resolve_path(out_cfg["checkpoints_dir"], root=root) / f"{exp_name}_last.pt"
    log_dir = resolve_path(out_cfg["logs_dir"], root=root) / exp_name
    csv_log_path = resolve_path(out_cfg["logs_dir"], root=root) / f"{exp_name}_history.csv"

    writer = SummaryWriter(log_dir=str(log_dir))
    csv_logger = CSVLogger(
        csv_log_path,
        fieldnames=[
            "epoch",
            "phase",
            "lr",
            "train_loss",
            "train_mae",
            "val_loss",
            "val_mae",
            "val_rmse",
            "val_cs_5",
            "val_cs_10",
            "seconds",
        ],
        append=resume is not None,
    )
    checkpoint = ModelCheckpoint(ckpt_path, mode="min")
    early_stopper = EarlyStopping(patience=patience, mode="min")

    def _build_optimizer(phase_name: str) -> tuple[torch.optim.Optimizer, Any]:
        """Create the optimizer/scheduler for frozen-head or fine-tune phase."""
        if phase_name == "frozen":
            model.freeze_backbone()
            opt = torch.optim.AdamW(
                filter(lambda p: p.requires_grad, model.parameters()),
                lr=lr_head,
                weight_decay=weight_decay,
            )
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(
                opt, T_max=max(1, freeze_epochs), eta_min=lr_head * 0.1
            )
        else:
            model.unfreeze_backbone()
            opt = torch.optim.AdamW(model.parameters(), lr=lr_finetune, weight_decay=weight_decay)
            remaining = max(1, total_epochs - freeze_epochs)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(
                opt, T_max=remaining, eta_min=lr_finetune * 0.05
            )
        return opt, sched

    start_epoch = 1
    resume_path: Path | None = None
    if resume is not None:
        resume_path = (
            last_ckpt_path
            if str(resume).lower() == "auto"
            else resolve_path(str(resume), root=root)
        )
        if not resume_path.is_file():
            raise FileNotFoundError(f"Resume checkpoint not found: {resume_path}")

        resume_ckpt = torch.load(resume_path, map_location=device, weights_only=False)
        model.load_state_dict(resume_ckpt["model_state_dict"])
        start_epoch = int(resume_ckpt.get("epoch", 0)) + 1
        resumed_phase = resume_ckpt.get("phase")
        phase = "finetune" if freeze_epochs == 0 or start_epoch > freeze_epochs else "frozen"
        optimizer, scheduler = _build_optimizer(phase)

        # Optimizer/scheduler state is only compatible within the same phase. If the
        # resumed checkpoint was the last frozen epoch, start fine-tuning with fresh
        # optimizer/scheduler state (the frozen optimizer only tracked head params).
        if resumed_phase == phase:
            if "optimizer_state_dict" in resume_ckpt:
                optimizer.load_state_dict(resume_ckpt["optimizer_state_dict"])
            if "scheduler_state_dict" in resume_ckpt:
                scheduler.load_state_dict(resume_ckpt["scheduler_state_dict"])
        else:
            print(
                f"Phase changed on resume ({resumed_phase or 'unknown'} -> {phase}); "
                "optimizer/scheduler state reset."
            )
        if scaler is not None and resume_ckpt.get("scaler_state_dict") is not None:
            scaler.load_state_dict(resume_ckpt["scaler_state_dict"])
        if "early_stopping_state" in resume_ckpt:
            early_stopper.load_state_dict(resume_ckpt["early_stopping_state"])
        if "checkpoint_state" in resume_ckpt:
            checkpoint.load_state_dict(resume_ckpt["checkpoint_state"])
        elif "best_metric" in resume_ckpt:
            checkpoint.best_value = float(resume_ckpt["best_metric"])
            checkpoint.best_epoch = int(resume_ckpt.get("best_epoch", resume_ckpt.get("epoch", 0)))

        print(
            f"Resuming '{exp_name}' from {resume_path} at epoch {start_epoch} ({phase}) | "
            f"best val MAE={checkpoint.best_value if checkpoint.best_value is not None else 'n/a'}"
        )
    else:
        phase = "frozen" if freeze_epochs > 0 else "finetune"
        optimizer, scheduler = _build_optimizer(phase)

    if start_epoch > total_epochs:
        print(
            f"Nothing to resume: checkpoint is at epoch {start_epoch - 1}, "
            f"target is {total_epochs}."
        )
        writer.close()
        return ckpt_path
    if early_stopper.should_stop:
        print("Resume checkpoint already completed early stopping; nothing to do.")
        writer.close()
        return ckpt_path

    print(
        f"Starting training '{exp_name}' on {device} (AMP={use_amp}) | "
        f"train={len(train_loader.dataset)}, val={len(val_loader.dataset)}, "
        f"epochs={total_epochs} (freeze={freeze_epochs}, start={start_epoch})"
    )

    for epoch in range(start_epoch, total_epochs + 1):
        if freeze_epochs > 0 and epoch == freeze_epochs + 1 and phase == "frozen":
            phase = "finetune"
            optimizer, scheduler = _build_optimizer(phase)
            print(f"Epoch {epoch}: Unfroze backbone for fine-tuning (lr={lr_finetune})")

        t0 = time.perf_counter()
        current_lr = float(optimizer.param_groups[0]["lr"])

        train_loss, train_metrics = _run_epoch(
            model,
            train_loader,
            criterion,
            device,
            optimizer=optimizer,
            scaler=scaler,
            use_amp=use_amp,
            desc=f"Epoch {epoch}/{total_epochs} [train]",
        )
        val_loss, val_metrics = _run_epoch(
            model,
            val_loader,
            criterion,
            device,
            optimizer=None,
            scaler=None,
            use_amp=use_amp,
            desc=f"Epoch {epoch}/{total_epochs} [val]",
        )
        scheduler.step()
        elapsed = time.perf_counter() - t0

        writer.add_scalar("loss/train", train_loss, epoch)
        writer.add_scalar("loss/val", val_loss, epoch)
        writer.add_scalar("mae/train", train_metrics["mae"], epoch)
        writer.add_scalar("mae/val", val_metrics["mae"], epoch)
        writer.add_scalar("rmse/val", val_metrics["rmse"], epoch)
        writer.add_scalar("cs_5/val", val_metrics["cs_5"], epoch)
        writer.add_scalar("lr", current_lr, epoch)

        csv_logger.log(
            {
                "epoch": epoch,
                "phase": phase,
                "lr": f"{current_lr:.6g}",
                "train_loss": round(train_loss, 4),
                "train_mae": round(train_metrics["mae"], 4),
                "val_loss": round(val_loss, 4),
                "val_mae": round(val_metrics["mae"], 4),
                "val_rmse": round(val_metrics["rmse"], 4),
                "val_cs_5": round(val_metrics["cs_5"], 2),
                "val_cs_10": round(val_metrics["cs_10"], 2),
                "seconds": round(elapsed, 2),
            }
        )

        saved = checkpoint.step(val_metrics["mae"], model, optimizer, epoch, val_metrics, config)
        star = " *" if saved else ""
        print(
            f"Epoch {epoch:02d}/{total_epochs} [{phase}] ({elapsed:.1f}s) | "
            f"train_loss={train_loss:.3f} train_mae={train_metrics['mae']:.2f} | "
            f"val_loss={val_loss:.3f} val_mae={val_metrics['mae']:.2f} "
            f"val_cs5={val_metrics['cs_5']:.1f}%{star}"
        )

        early_stopper.step(val_metrics["mae"])
        _save_last_checkpoint(
            last_ckpt_path,
            epoch=epoch,
            phase=phase,
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            scaler=scaler,
            early_stopper=early_stopper,
            checkpoint=checkpoint,
            config=config,
            train_metrics=train_metrics,
            val_metrics=val_metrics,
            use_amp=use_amp,
        )

        if early_stopper.should_stop:
            print(
                f"Early stopping triggered at epoch {epoch} "
                f"(best val MAE={checkpoint.best_value:.3f})"
            )
            break

    writer.close()
    if checkpoint.best_value is None:
        print(f"No best checkpoint recorded; last checkpoint -> {last_ckpt_path}")
    else:
        best_epoch = checkpoint.best_epoch if checkpoint.best_epoch is not None else -1
        print(
            f"Best checkpoint (epoch {best_epoch}, {checkpoint.best_value:.3f} val MAE) "
            f"saved -> {ckpt_path}"
        )
        print(f"Last checkpoint -> {last_ckpt_path}")
    return ckpt_path


def main() -> None:
    """CLI entry point for CNN training."""
    parser = argparse.ArgumentParser(description="Train CNN age estimator.")
    parser.add_argument("--config", type=str, default="configs/resnet50.yaml", help="Path to YAML config.")
    parser.add_argument("--max-samples", type=int, default=None, help="Cap training samples (smoke test).")
    parser.add_argument("--epochs", type=int, default=None, help="Override total epochs.")
    parser.add_argument("--freeze-epochs", type=int, default=None, help="Override frozen backbone epochs.")
    parser.add_argument("--suffix", type=str, default="", help="Optional experiment name suffix.")
    parser.add_argument(
        "--resume",
        nargs="?",
        const="auto",
        default=None,
        help="Resume from <experiment>_last.pt (or an explicit checkpoint path).",
    )
    args = parser.parse_args()

    cfg = load_config(args.config)
    train_model(
        cfg,
        max_samples=args.max_samples,
        epochs_override=args.epochs,
        freeze_epochs_override=args.freeze_epochs,
        experiment_suffix=args.suffix,
        resume=args.resume,
    )


if __name__ == "__main__":
    main()
