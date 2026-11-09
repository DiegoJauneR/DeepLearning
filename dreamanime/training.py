"""Entrenamiento reproducible, checkpoints y registro de evidencia experimental."""

from __future__ import annotations

import csv
import json
import math
import os
import platform
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

from .models import build_model


@dataclass
class TrainConfig:
    model_type: str
    epochs: int = 30
    batch_size: int = 64
    learning_rate: float = 0.001
    latent_dim: int = 64
    base_channels: int = 32
    beta: float = 0.001
    kl_warmup_epochs: int = 10
    seed: int = 42
    num_workers: int = 0
    device: str = "auto"
    checkpoint_every: int = 5

    def __post_init__(self) -> None:
        self.model_type = self.model_type.lower()
        if self.model_type not in {"ae", "vae"}:
            raise ValueError("model_type debe ser 'ae' o 'vae'.")
        for name in ("epochs", "batch_size", "latent_dim", "base_channels", "checkpoint_every"):
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool) or value < 1:
                raise ValueError(f"{name} debe ser un entero positivo.")
        if not math.isfinite(self.learning_rate) or self.learning_rate <= 0:
            raise ValueError("learning_rate debe ser finito y positivo.")
        if not math.isfinite(self.beta) or self.beta < 0:
            raise ValueError("beta debe ser finito y no negativo.")
        if self.kl_warmup_epochs < 0 or self.num_workers < 0:
            raise ValueError("kl_warmup_epochs y num_workers no pueden ser negativos.")
        if self.seed < 0 or self.seed >= 2**32:
            raise ValueError("seed debe estar en el rango [0, 2**32).")


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def resolve_device(device: str = "auto") -> torch.device:
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    result = torch.device(device)
    if result.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("Se solicitó CUDA, pero no hay una GPU CUDA disponible.")
    return result


def environment_info(device: torch.device | str = "cpu") -> dict[str, Any]:
    result: dict[str, Any] = {
        "python": platform.python_version(),
        "pytorch": str(torch.__version__),
        "platform": platform.platform(),
        "cpu": platform.processor() or platform.machine(),
        "logical_cpu_count": os.cpu_count(),
        "torch_threads": torch.get_num_threads(),
        "device": str(device),
        "cuda_available": torch.cuda.is_available(),
        "cuda_version": torch.version.cuda,
        "ram_total_gib": None,
        "ram_available_gib": None,
    }
    if torch.device(device).type == "cuda":
        properties = torch.cuda.get_device_properties(torch.device(device))
        result.update(gpu=properties.name, gpu_memory_gib=properties.total_memory / 2**30)
    try:
        import psutil

        memory = psutil.virtual_memory()
        result.update(ram_total_gib=memory.total / 2**30, ram_available_gib=memory.available / 2**30)
    except ImportError:
        # psutil es opcional: no se inventan mediciones si no está instalado.
        pass
    return result


def _seed_worker(worker_id: int) -> None:
    worker_seed = torch.initial_seed() % (2**32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def loss_components(
    model: nn.Module, images: Tensor, beta: float
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """MSE promedio en [-1,1]; KL sumada en z y promediada en el batch."""
    output = model(images)
    if model.model_type == "vae":
        reconstruction, mu, logvar = output
        kl = -0.5 * (1.0 + logvar - mu.square() - logvar.exp()).sum(dim=1).mean()
    else:
        reconstruction = output
        kl = images.new_zeros(())
    mse = F.mse_loss(reconstruction, images)
    return mse + beta * kl, mse, kl, reconstruction


def _run_epoch(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    beta: float,
    optimizer: torch.optim.Optimizer | None = None,
) -> dict[str, float]:
    model.train(optimizer is not None)
    totals = {"loss": 0.0, "mse": 0.0, "kl": 0.0}
    count = 0
    with torch.set_grad_enabled(optimizer is not None):
        for images in loader:
            images = images.to(device, non_blocking=device.type == "cuda")
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
            loss, mse, kl, _ = loss_components(model, images, beta)
            if not torch.isfinite(loss):
                raise FloatingPointError("Pérdida no finita: revise datos e hiperparámetros.")
            if optimizer is not None:
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0, error_if_nonfinite=True)
                optimizer.step()
            batch_size = images.shape[0]
            count += batch_size
            for key, value in (("loss", loss), ("mse", mse), ("kl", kl)):
                totals[key] += float(value.detach()) * batch_size
    return {key: value / count for key, value in totals.items()}


def _write_json(path: Path, content: Any) -> None:
    path.write_text(json.dumps(content, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")


def _save_history(directory: Path, history: list[dict[str, Any]]) -> None:
    _write_json(directory / "history.json", history)
    with (directory / "history.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(history[0]))
        writer.writeheader()
        writer.writerows(history)


def _save_samples(model: nn.Module, images: Tensor, z: Tensor, directory: Path, epoch: int) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    model.eval()
    with torch.inference_mode():
        output = model(images)
        reconstruction = output[0] if model.model_type == "vae" else output
        rows = [images, reconstruction]
        labels = ["Original", "Reconstrucción"]
        if model.model_type == "vae":
            rows.append(model.decode(z))
            labels.append("Generación N(0,I)")
    count = images.shape[0]
    figure, axes = plt.subplots(len(rows), count, figsize=(count * 1.6, len(rows) * 1.9), squeeze=False)
    for row_index, (batch, label) in enumerate(zip(rows, labels)):
        for column, tensor in enumerate(batch):
            image = ((tensor.detach().cpu().permute(1, 2, 0).numpy() + 1) / 2).clip(0, 1)
            axes[row_index, column].imshow(image)
            axes[row_index, column].set_xticks([])
            axes[row_index, column].set_yticks([])
            if column == 0:
                axes[row_index, column].set_ylabel(label, fontsize=9)
    figure.suptitle(f"{model.model_type.upper()} · época {epoch}")
    figure.tight_layout()
    figure.savefig(directory / f"epoch_{epoch:04d}.png", dpi=120)
    plt.close(figure)


def train_model(
    train_dataset: Dataset,
    val_dataset: Dataset,
    output_dir: str | Path,
    config: TrainConfig,
) -> dict[str, Any]:
    """Entrena un modelo sin consultar el conjunto de prueba.

    Cada elemento del dataset debe ser un Tensor (3,64,64), con valores [-1,1].
    Los checkpoints son propios de esta ejecución. Para conservar ejecuciones
    anteriores, el llamador debe utilizar directorios de salida distintos.
    """
    if len(train_dataset) == 0 or len(val_dataset) == 0:
        raise ValueError("Entrenamiento y validación deben contener al menos una imagen.")
    seed_everything(config.seed)
    device = resolve_device(config.device)
    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    samples_dir = directory / "samples"
    samples_dir.mkdir(exist_ok=True)
    for name, dataset in (("train", train_dataset), ("validation", val_dataset)):
        sample = dataset[0]
        if not isinstance(sample, Tensor) or sample.shape != (3, 64, 64):
            raise ValueError(f"{name}: se requiere un tensor RGB (3,64,64) por muestra.")
        if not sample.is_floating_point() or not torch.isfinite(sample).all():
            raise ValueError(f"{name}: las imágenes deben ser tensores flotantes finitos.")
        if sample.min() < -1.0001 or sample.max() > 1.0001:
            raise ValueError(f"{name}: las imágenes deben estar normalizadas a [-1,1].")
    generator = torch.Generator().manual_seed(config.seed)
    common = dict(
        batch_size=config.batch_size,
        num_workers=config.num_workers,
        pin_memory=device.type == "cuda",
        worker_init_fn=_seed_worker,
    )
    train_loader = DataLoader(train_dataset, shuffle=True, generator=generator, **common)
    val_loader = DataLoader(val_dataset, shuffle=False, **common)
    model = build_model(config.model_type, config.latent_dim, config.base_channels).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate)
    environment = environment_info(device)
    environment["parameter_count"] = sum(parameter.numel() for parameter in model.parameters())
    environment["train_samples"] = len(train_dataset)
    environment["validation_samples"] = len(val_dataset)
    _write_json(directory / "config.json", asdict(config))
    _write_json(directory / "environment.json", environment)
    examples = torch.stack([val_dataset[index] for index in range(min(8, len(val_dataset)))]).to(device)
    fixed_z = torch.randn(len(examples), config.latent_dim, generator=torch.Generator().manual_seed(config.seed + 1)).to(device)
    history: list[dict[str, Any]] = []
    best_val_mse = float("inf")
    best_epoch = 0
    started = time.perf_counter()
    for epoch in range(1, config.epochs + 1):
        epoch_started = time.perf_counter()
        warmup = min(1.0, epoch / config.kl_warmup_epochs) if config.kl_warmup_epochs else 1.0
        beta = config.beta * warmup if config.model_type == "vae" else 0.0
        train_metrics = _run_epoch(model, train_loader, device, beta, optimizer)
        val_metrics = _run_epoch(model, val_loader, device, beta)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        epoch_seconds = time.perf_counter() - epoch_started
        row = {
            "epoch": epoch,
            "beta": beta,
            **{f"train_{key}": value for key, value in train_metrics.items()},
            **{f"val_{key}": value for key, value in val_metrics.items()},
            "epoch_seconds": epoch_seconds,
            "train_iterations": len(train_loader),
            "validation_iterations": len(val_loader),
            "train_samples": len(train_dataset),
            "validation_samples": len(val_dataset),
            "elapsed_seconds": time.perf_counter() - started,
        }
        history.append(row)
        improved = val_metrics["mse"] < best_val_mse
        if improved:
            best_val_mse, best_epoch = val_metrics["mse"], epoch
        checkpoint = {
            "format_version": 1,
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "config": asdict(config),
            "best_epoch": best_epoch,
            "best_val_mse": best_val_mse,
            "metrics": row,
            "environment": environment,
            "torch_rng_state": torch.get_rng_state(),
            "loader_rng_state": generator.get_state(),
        }
        torch.save(checkpoint, directory / "last.pt")
        if improved:
            torch.save(checkpoint, directory / "best.pt")
        if epoch % config.checkpoint_every == 0 or epoch == config.epochs:
            torch.save(checkpoint, directory / f"epoch_{epoch:04d}.pt")
        _save_history(directory, history)
        if epoch == 1 or epoch % config.checkpoint_every == 0 or epoch == config.epochs:
            _save_samples(model, examples, fixed_z, samples_dir, epoch)
        print(
            f"{config.model_type.upper()} {epoch:03d}/{config.epochs:03d} "
            f"train MSE={train_metrics['mse']:.5f} val MSE={val_metrics['mse']:.5f} "
            f"KL={val_metrics['kl']:.3f} beta={beta:.5f} ({epoch_seconds:.1f}s)",
            flush=True,
        )
    summary = {
        "model_type": config.model_type,
        "best_epoch": best_epoch,
        "best_val_mse": best_val_mse,
        "total_seconds": time.perf_counter() - started,
        "epochs": config.epochs,
        "best_checkpoint": str(directory / "best.pt"),
        "last_checkpoint": str(directory / "last.pt"),
        "history_path": str(directory / "history.csv"),
        "config": asdict(config),
        "environment": environment,
    }
    _write_json(directory / "summary.json", summary)
    return {**summary, "history": history}


def load_model(
    checkpoint_path: str | Path, device: str = "cpu"
) -> tuple[nn.Module, dict[str, Any]]:
    """Carga checkpoints propios con deserialización restringida de PyTorch."""
    target = resolve_device(device)
    checkpoint = torch.load(checkpoint_path, map_location=target, weights_only=True)
    config = checkpoint["config"]
    model = build_model(config["model_type"], config["latent_dim"], config["base_channels"])
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(target).eval()
    return model, checkpoint
