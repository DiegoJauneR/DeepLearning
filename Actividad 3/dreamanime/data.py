"""Descarga pública, auditoría y particiones sin fuga por imágenes duplicadas."""

from __future__ import annotations

import hashlib
import json
import math
import urllib.error
import urllib.request
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageOps, UnidentifiedImageError
from torch.utils.data import Dataset

DATASET_URL = "https://www.kaggle.com/datasets/splcher/animefacedataset"
DOWNLOAD_URL = "https://www.kaggle.com/api/v1/datasets/download/splcher/animefacedataset"
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}


def download_dataset(destination="data/raw") -> Path:
    """Descarga sin credenciales; nunca sobrescribe un directorio de imágenes existente."""
    destination = Path(destination).resolve()
    destination.mkdir(parents=True, exist_ok=True)
    marker = destination / "download.json"
    if marker.exists() and any(p.suffix.lower() in IMAGE_EXTENSIONS for p in destination.rglob("*")):
        return destination
    archive = destination / "animefacedataset.zip"
    if not archive.exists():
        partial = archive.with_suffix(".zip.part")
        request = urllib.request.Request(DOWNLOAD_URL, headers={"User-Agent": "DreamAnime-Educational/1.0"})
        try:
            with urllib.request.urlopen(request, timeout=90) as response, partial.open("wb") as target:
                total = int(response.headers.get("Content-Length", 0))
                written, previous = 0, -1
                while chunk := response.read(1024 * 1024):
                    target.write(chunk)
                    written += len(chunk)
                    progress = written // (25 * 1024 * 1024)
                    if progress != previous:
                        print(f"Descarga: {written / 1024**2:.1f} / {total / 1024**2:.1f} MiB", flush=True)
                        previous = progress
            if not zipfile.is_zipfile(partial):
                raise ValueError("Kaggle no entregó un ZIP. Descarga manualmente desde " + DATASET_URL)
            partial.replace(archive)
        except (urllib.error.URLError, TimeoutError) as exc:
            raise RuntimeError(
                "No se pudo descargar Kaggle. Descarga el ZIP en el navegador, "
                f"extráelo en {destination} y utiliza --data-dir. Fuente: {DATASET_URL}"
            ) from exc
    with zipfile.ZipFile(archive) as zipped:
        for item in zipped.infolist():
            target = (destination / item.filename).resolve()
            if not target.is_relative_to(destination):
                raise ValueError(f"Ruta insegura dentro del ZIP: {item.filename}")
        for item in zipped.infolist():
            # Reanuda una extracción parcial sin reemplazar archivos del usuario.
            if not (destination / item.filename).exists():
                zipped.extract(item, destination)
    marker.write_text(json.dumps({"source": DATASET_URL, "archive_bytes": archive.stat().st_size}, indent=2))
    return destination


def scan_images(root) -> pd.DataFrame:
    """Audita todas las imágenes. SHA256 de RGB detecta copias de contenido exacto.

    Los promedios de color usan una miniatura de 32x32 para acotar memoria.
    No se infiere género, identidad ni etiquetas de expresión.
    """
    root = Path(root).resolve()
    paths = sorted(p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS)
    rows, invalid = [], []
    for index, path in enumerate(paths):
        try:
            with Image.open(path) as original:
                original.load()
                width, height = original.size
                mode, fmt, channels = original.mode, original.format, len(original.getbands())
                rgb = ImageOps.exif_transpose(original).convert("RGB")
                digest = hashlib.sha256(str(rgb.size).encode() + rgb.tobytes()).hexdigest()
                small = rgb.resize((32, 32), Image.Resampling.BILINEAR)
                pixels = np.asarray(small, dtype=np.float32) / 255.0
                means = pixels.mean(axis=(0, 1))
                hsv = np.asarray(small.convert("HSV"), dtype=np.float32) / 255.0
            rows.append({"path": str(path), "width": width, "height": height,
                         "channels": channels, "mode": mode, "format": fmt,
                         "sha256": digest, "r_mean": float(means[0]),
                         "g_mean": float(means[1]), "b_mean": float(means[2]),
                         "brightness": float(pixels.mean()), "saturation": float(hsv[..., 1].mean())})
        except (UnidentifiedImageError, OSError, ValueError) as exc:
            invalid.append({"path": str(path), "error": str(exc)})
        if (index + 1) % 10000 == 0:
            print(f"Auditadas {index + 1}/{len(paths)} imágenes", flush=True)
    if not rows:
        raise ValueError(f"No hay imágenes legibles en {root}")
    frame = pd.DataFrame(rows)
    frame.attrs["invalid_images"] = invalid
    frame.attrs["source"] = DATASET_URL
    return frame


def split_manifest(manifest, seed=42, train_fraction=.8, val_fraction=.1, max_samples=None):
    """Partición por hash; ninguna copia exacta puede aparecer en dos subconjuntos.

    max_samples limita grupos únicos antes de particionar y puede excederse si
    existen copias del mismo contenido. Las proporciones son por grupo, aproximadas.
    """
    if not 0 < train_fraction < 1 or not 0 < val_fraction < 1 or train_fraction + val_fraction >= 1:
        raise ValueError("Las fracciones deben ser positivas y dejar un conjunto de prueba.")
    if not {"path", "sha256"}.issubset(manifest.columns):
        raise ValueError("El manifiesto necesita path y sha256.")
    groups = np.array(sorted(manifest.sha256.unique()))
    rng = np.random.default_rng(seed)
    rng.shuffle(groups)
    if max_samples is not None:
        if int(max_samples) < 3:
            raise ValueError("max_samples debe ser al menos 3, o None.")
        groups = groups[:int(max_samples)]
    if len(groups) < 3:
        raise ValueError("Se necesitan al menos tres imágenes únicas para train/val/test.")
    n_train = min(max(1, int(len(groups) * train_fraction)), len(groups) - 2)
    n_val = min(max(1, int(len(groups) * val_fraction)), len(groups) - n_train - 1)
    labels = ["train"] * n_train + ["val"] * n_val + ["test"] * (len(groups) - n_train - n_val)
    assignment = dict(zip(groups.tolist(), labels))
    result = manifest[manifest.sha256.isin(groups)].copy()
    result["split"] = result.sha256.map(assignment)
    return result.sort_values("path").reset_index(drop=True)


class AnimeFaceDataset(Dataset):
    """RGB, resize determinista y normalización [0,255] -> [-1,1]."""

    def __init__(self, manifest, image_size=64):
        if image_size != 64:
            raise ValueError("Las arquitecturas del proyecto usan image_size=64.")
        self.manifest = manifest.reset_index(drop=True).copy()
        self.paths = self.manifest["path"].tolist()
        self.image_size = image_size

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        with Image.open(self.paths[index]) as source:
            rgb = ImageOps.exif_transpose(source).convert("RGB").resize(
                (self.image_size, self.image_size), Image.Resampling.BILINEAR)
            array = np.array(rgb, dtype=np.float32) / 127.5 - 1.0
        return torch.from_numpy(array.transpose(2, 0, 1).copy())


def run_eda(manifest, output_dir):
    """Guarda estadísticas reales y gráficos de la auditoría completa."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    summary = {
        "source": DATASET_URL,
        "n_images": len(manifest), "n_unique": int(manifest.sha256.nunique()),
        "exact_duplicates": int(len(manifest) - manifest.sha256.nunique()),
        "formats": {str(k): int(v) for k, v in manifest["format"].value_counts().items()},
        "modes": {str(k): int(v) for k, v in manifest["mode"].value_counts().items()},
        "channels": {str(k): int(v) for k, v in manifest.channels.value_counts().items()},
        "dimensions": {f"{w}x{h}": int(n) for (w, h), n in manifest.groupby(["width", "height"]).size().items()},
        "invalid_images": manifest.attrs.get("invalid_images", []),
        "color_means": {c: float(manifest[c].mean()) for c in ["r_mean", "g_mean", "b_mean", "brightness", "saturation"]},
        "limitations": "Sin etiquetas de género, expresión o estilo. Colores no equivalen a diversidad semántica. Duplicados aproximados no detectados."
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    sample = manifest.sample(min(36, len(manifest)), random_state=42)
    fig, axes = plt.subplots(math.ceil(len(sample) / 6), 6, figsize=(10, 10), squeeze=False)
    for ax in axes.flat:
        ax.axis("off")
    for ax, path in zip(axes.flat, sample.path):
        with Image.open(path) as im:
            ax.imshow(im.convert("RGB"))
    fig.suptitle("Muestra aleatoria del dataset (semilla 42)")
    fig.tight_layout()
    fig.savefig(output_dir / "samples.png", dpi=140)
    plt.close(fig)
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.5))
    for column, color in [("r_mean", "red"), ("g_mean", "green"), ("b_mean", "blue")]:
        axes[0].hist(manifest[column], bins=35, alpha=.4, color=color, label=column)
    axes[0].legend()
    axes[0].set_title("Color medio por imagen")
    axes[1].hist(manifest.brightness, bins=35, color="#6455bb")
    axes[1].set_title("Brillo medio RGB")
    axes[2].hist(manifest.saturation, bins=35, color="#cf768f")
    axes[2].set_title("Saturación media HSV")
    for ax in axes:
        ax.set_xlabel("Valor normalizado [0,1]")
        ax.set_ylabel("Imágenes")
    fig.tight_layout()
    fig.savefig(output_dir / "color_distributions.png", dpi=140)
    plt.close(fig)
    dimensions = manifest.groupby(["width", "height"]).size().sort_values(ascending=False).head(15)
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.bar([f"{w}x{h}" for w, h in dimensions.index], dimensions.values, color="#6455bb")
    ax.set(title="Dimensiones originales (15 más frecuentes)", xlabel="Ancho x alto", ylabel="Imágenes")
    ax.tick_params(axis="x", rotation=45)
    fig.tight_layout()
    fig.savefig(output_dir / "image_sizes.png", dpi=140)
    plt.close(fig)
    return summary
