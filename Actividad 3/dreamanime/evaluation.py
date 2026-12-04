"""Evaluación reproducible de reconstrucciones y exploración del espacio latente.

Las métricas de reconstrucción se calculan en RGB [0, 1]. No son métricas
de realismo ni sustituyen una inspección visual de las muestras generadas.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image, ImageOps
import torch
from torch.utils.data import DataLoader

from .training import load_model


def _pixels(tensor: torch.Tensor) -> torch.Tensor:
    """Convierte la convención de entrenamiento [-1, 1] a RGB [0, 1]."""
    return ((tensor + 1.0) / 2.0).clamp(0.0, 1.0)


def _reconstruct(model: torch.nn.Module, images: torch.Tensor) -> torch.Tensor:
    if model.model_type.lower() == "vae":
        mu, _ = model.encode(images)
        return model.decode(mu)
    return model(images)


def _latent(model: torch.nn.Module, images: torch.Tensor) -> torch.Tensor:
    encoded = model.encode(images)
    return encoded[0] if model.model_type.lower() == "vae" else encoded


def _image(tensor: torch.Tensor) -> np.ndarray:
    return _pixels(tensor.detach().cpu()).permute(1, 2, 0).numpy()


def _write_json(path: Path, value: dict | list) -> None:
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")


def evaluate_model(
    model: torch.nn.Module,
    dataset,
    batch_size: int = 64,
    device: str | torch.device = "cpu",
) -> dict:
    """Evalúa una vez todas las imágenes; el VAE utiliza la media posterior.

    PSNR es la media de los PSNR individuales, con MSE mínimo 1e-12
    (120 dB para reconstrucciones exactas), para producir JSON finito.
    """
    if len(dataset) == 0:
        raise ValueError("La evaluación necesita al menos una imagen.")
    if batch_size < 1:
        raise ValueError("batch_size debe ser positivo.")
    model = model.to(device)
    model.eval()
    totals = {"mse": 0.0, "mae": 0.0, "psnr_mean_db": 0.0}
    count = 0
    with torch.inference_mode():
        for images in DataLoader(dataset, batch_size=batch_size, shuffle=False):
            images = images.to(device)
            difference = _pixels(_reconstruct(model, images)) - _pixels(images)
            flat = difference.flatten(1)
            mse = flat.square().mean(1)
            totals["mse"] += mse.sum().item()
            totals["mae"] += flat.abs().mean(1).sum().item()
            totals["psnr_mean_db"] += (-10.0 * torch.log10(mse.clamp_min(1e-12))).sum().item()
            count += images.shape[0]
    return {"n_images": count, **{key: value / count for key, value in totals.items()}}


def plot_reconstructions(
    model: torch.nn.Module,
    dataset,
    output_path: str | Path,
    count: int = 8,
    device: str | torch.device = "cpu",
) -> Path:
    """Muestra el mismo subconjunto fijo para permitir comparar modelos."""
    if len(dataset) == 0 or count < 1:
        raise ValueError("Se necesita un dataset no vacío y count positivo.")
    count = min(count, len(dataset))
    images = torch.stack([dataset[index] for index in range(count)]).to(device)
    model = model.to(device).eval()
    with torch.inference_mode():
        reconstructions = _reconstruct(model, images)
    figure, axes = plt.subplots(2, count, figsize=(1.65 * count, 3.7), squeeze=False)
    for index in range(count):
        axes[0, index].imshow(_image(images[index]))
        axes[1, index].imshow(_image(reconstructions[index]))
        axes[0, index].set_title(f"Ejemplo {index + 1}", fontsize=9)
        for row in range(2):
            axes[row, index].set_xticks([])
            axes[row, index].set_yticks([])
    axes[0, 0].set_ylabel("Original")
    axes[1, 0].set_ylabel("Reconstrucción")
    figure.suptitle(f"{model.model_type.upper()}: conjunto de prueba")
    figure.tight_layout()
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(figure)
    return path


def _save_grid(images: torch.Tensor, path: Path, title: str, columns: int = 8) -> Path:
    count = len(images)
    columns = min(columns, count)
    rows = (count + columns - 1) // columns
    figure, axes = plt.subplots(rows, columns, figsize=(1.6 * columns, 1.6 * rows + 0.5), squeeze=False)
    for index, axis in enumerate(axes.flat):
        axis.axis("off")
        if index < count:
            axis.imshow(_image(images[index]))
    figure.suptitle(title)
    figure.tight_layout()
    figure.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(figure)
    return path


def plot_latent_analysis(
    model: torch.nn.Module,
    dataset,
    output_dir: str | Path,
    device: str | torch.device = "cpu",
    max_samples: int = 256,
    seed: int = 42,
) -> dict:
    """PCA, interpolación y, para VAE, muestreo/traversal sin etiquetas inferidas.

    Se colorea PCA usando el RGB medio real de cada imagen. Los ejes latentes
    no tienen una interpretación semántica garantizada. Las medidas de
    diversidad son descriptivas, no una prueba de ausencia de colapso.
    """
    if len(dataset) < 2 or max_samples < 2:
        raise ValueError("El análisis latente necesita al menos dos imágenes.")
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    model = model.to(device).eval()
    indices = np.linspace(0, len(dataset) - 1, min(max_samples, len(dataset)), dtype=int)
    images = torch.stack([dataset[int(index)] for index in indices])
    latent_batches = []
    with torch.inference_mode():
        for batch in images.split(64):
            latent_batches.append(_latent(model, batch.to(device)).cpu())
    latents = torch.cat(latent_batches).numpy()
    centered = latents - latents.mean(axis=0, keepdims=True)
    left, singular, _ = np.linalg.svd(centered, full_matrices=False)
    projection = np.zeros((len(latents), 2))
    components = min(2, len(singular))
    projection[:, :components] = left[:, :components] * singular[:components]
    variance_total = float(np.square(singular).sum())
    explained = np.square(singular[:components]) / variance_total if variance_total > 0 else np.zeros(components)
    colors = _pixels(images).mean(dim=(2, 3)).numpy()
    figure, axis = plt.subplots(figsize=(7, 5))
    axis.scatter(projection[:, 0], projection[:, 1], c=colors, edgecolors="#555555", linewidths=0.3, s=28)
    axis.set(xlabel="Componente principal 1", ylabel="Componente principal 2", title=f"{model.model_type.upper()}: PCA del espacio latente\nColor de cada punto: RGB medio de la imagen")
    figure.tight_layout()
    pca_path = output / "latent_pca.png"
    figure.savefig(pca_path, dpi=150)
    plt.close(figure)

    with torch.inference_mode():
        endpoints = torch.as_tensor(latents[[0, -1]], device=device)
        alpha = torch.linspace(0, 1, 9, device=device).unsqueeze(1)
        interpolation = model.decode((1 - alpha) * endpoints[0] + alpha * endpoints[1]).cpu()
    interpolation_path = _save_grid(
        torch.cat([images[0:1], interpolation, images[-1:]]),
        output / "latent_interpolation.png",
        "Original A | 9 decodificaciones: z(A) → z(B) | Original B",
        columns=11,
    )
    result = {
        "model_type": model.model_type,
        "n_encoded_images": len(images),
        "pca_explained_variance_ratio": explained.tolist(),
        "latent_std_mean": float(latents.std(axis=0).mean()),
        "paths": {"pca": str(pca_path), "interpolation": str(interpolation_path)},
        "interpretation": "PCA e interpolaciones son descriptivas. Ningún eje se asume asociado a género, expresión o identidad.",
    }
    if model.model_type.lower() == "vae":
        generator = torch.Generator(device="cpu").manual_seed(seed)
        noise = torch.randn(32, model.latent_dim, generator=generator).to(device)
        with torch.inference_mode():
            generated = model.decode(noise).cpu()
        samples_path = _save_grid(generated, output / "prior_samples.png", "VAE: 32 muestras de z ~ N(0, I)")
        dimensions = min(4, model.latent_dim)
        values = torch.linspace(-3, 3, 7, device=device)
        baseline = torch.tensor(latents[0], device=device)
        traversal_latents = baseline.repeat(dimensions * len(values), 1)
        for dim in range(dimensions):
            traversal_latents[dim * len(values):(dim + 1) * len(values), dim] = values
        with torch.inference_mode():
            traversal = model.decode(traversal_latents).cpu()
        figure, axes = plt.subplots(dimensions, len(values), figsize=(11, 1.6 * dimensions + 0.8), squeeze=False)
        for dim in range(dimensions):
            for col, value in enumerate(values.cpu().tolist()):
                axis = axes[dim, col]
                axis.imshow(_image(traversal[dim * len(values) + col]))
                axis.set_xticks([])
                axis.set_yticks([])
                if dim == 0:
                    axis.set_title(f"{value:.0f}")
                if col == 0:
                    axis.set_ylabel(f"z[{dim}]")
        figure.suptitle("VAE: variar una coordenada y fijar las demás en μ de una imagen")
        figure.tight_layout()
        traversal_path = output / "latent_traversal.png"
        figure.savefig(traversal_path, dpi=150, bbox_inches="tight")
        plt.close(figure)
        generated_flat = _pixels(generated).flatten(1)
        distances = torch.pdist(generated_flat).square() / generated_flat.shape[1]
        result.update({
            "prior_seed": seed,
            "generated_pairwise_mse_mean": float(distances.mean()),
            "generated_pixel_variance_mean": float(_pixels(generated).var(0, unbiased=False).mean()),
            "reference_pixel_variance_mean": float(_pixels(images).var(0, unbiased=False).mean()),
            "diversity_note": "La varianza y distancia entre muestras solo detectan similitud global; no miden realismo ni demuestran ausencia de colapso.",
        })
        result["paths"].update({"samples": str(samples_path), "traversal": str(traversal_path)})
    _write_json(output / "latent_analysis.json", result)
    return result


def compare_runs(
    run_dirs: Sequence[str | Path],
    test_dataset,
    output_dir: str | Path,
    batch_size: int = 64,
    device: str | torch.device = "cpu",
) -> pd.DataFrame:
    """Evalúa best.pt de cada ejecución sobre el mismo test, sin reajustar pesos."""
    if not run_dirs:
        raise ValueError("Se necesita al menos una ejecución para comparar.")
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    rows = []
    figure, axes = plt.subplots(len(run_dirs), 2, figsize=(12, 4 * len(run_dirs)), squeeze=False)
    for index, run_dir in enumerate(run_dirs):
        run = Path(run_dir)
        model, checkpoint = load_model(run / "best.pt", device=str(device))
        metrics = evaluate_model(model, test_dataset, batch_size=batch_size, device=device)
        rows.append({
            "model": model.model_type.upper(),
            "run": str(run),
            "best_epoch": checkpoint.get("epoch"),
            "parameters": sum(parameter.numel() for parameter in model.parameters()),
            **metrics,
        })
        plot_reconstructions(model, test_dataset, output / f"{run.name}_reconstructions.png", device=device)
        history = pd.read_csv(run / "history.csv")
        for axis, metric, label in zip(axes[index], ("loss", "mse"), ("Objetivo de entrenamiento", "MSE de reconstrucción [-1, 1]")):
            for split, display in (("train", "Entrenamiento"), ("val", "Validación")):
                column = f"{split}_{metric}"
                if column in history:
                    axis.plot(history["epoch"], history[column], label=display)
            axis.set(title=f"{model.model_type.upper()}: {label}", xlabel="Época", ylabel=label)
            axis.grid(alpha=0.25)
            if axis.lines:
                axis.legend()
        axes[index, 0].text(0.02, 0.02, "El objetivo VAE incluye KL; no comparar directamente con AE.", transform=axes[index, 0].transAxes, fontsize=8, wrap=True)
    figure.tight_layout()
    figure.savefig(output / "learning_curves.png", dpi=150, bbox_inches="tight")
    plt.close(figure)
    frame = pd.DataFrame(rows)
    frame.to_csv(output / "comparison.csv", index=False)
    _write_json(output / "comparison.json", rows)
    return frame


def external_demo(
    checkpoint_paths: Sequence[str | Path],
    image_path: str | Path,
    output_dir: str | Path,
    device: str | torch.device = "cpu",
) -> Path:
    """Reconstruye una imagen externa con idéntico procesamiento RGB 64x64.

    El usuario debe comprobar que la imagen no pertenece al dataset utilizado.
    Se guarda su ruta, formato y tamaño original como trazabilidad.
    """
    if not checkpoint_paths:
        raise ValueError("Se necesita al menos un checkpoint.")
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    source = Path(image_path)
    with Image.open(source) as opened:
        original_size = list(opened.size)
        original_format = opened.format
        rgb = ImageOps.exif_transpose(opened).convert("RGB").resize((64, 64), Image.Resampling.BILINEAR)
    array = np.asarray(rgb, dtype=np.float32).copy() / 127.5 - 1.0
    image_tensor = torch.from_numpy(array).permute(2, 0, 1)
    originals = [image_tensor]
    titles = ["Imagen externa\nRGB 64 × 64"]
    metrics = []
    for checkpoint_path in checkpoint_paths:
        model, checkpoint = load_model(checkpoint_path, device=str(device))
        model.eval()
        with torch.inference_mode():
            reconstruction = _reconstruct(model, image_tensor.unsqueeze(0).to(device))[0].cpu()
        originals.append(reconstruction)
        titles.append(f"{model.model_type.upper()}\nReconstrucción")
        metrics.append({"model": model.model_type, "checkpoint": str(checkpoint_path), **evaluate_model(model, [image_tensor], batch_size=1, device=device)})
    figure, axes = plt.subplots(1, len(originals), figsize=(3 * len(originals), 3.7), squeeze=False)
    for axis, tensor, title in zip(axes[0], originals, titles):
        axis.imshow(_image(tensor))
        axis.set_title(title)
        axis.axis("off")
    figure.tight_layout()
    path = output / "external_reconstruction.png"
    figure.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(figure)
    _write_json(output / "external_demo.json", {"source_image": str(source.resolve()), "original_size": original_size, "original_format": original_format, "metrics": metrics, "note": "Una sola imagen externa demuestra inferencia; no mide generalización poblacional."})
    return path
