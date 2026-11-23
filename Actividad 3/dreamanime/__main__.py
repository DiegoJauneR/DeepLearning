"""Interfaz de línea de comandos: python -m dreamanime --help."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

import pandas as pd
import torch

from .data import IMAGE_EXTENSIONS, AnimeFaceDataset, download_dataset, run_eda, scan_images, split_manifest
from .evaluation import compare_runs, external_demo, plot_latent_analysis
from .training import TrainConfig, load_model, resolve_device, train_model


def parser():
    p = argparse.ArgumentParser(description="DreamAnime: Autoencoder y VAE de rostros anime")
    p.add_argument("command", choices=["download", "prepare", "train", "evaluate", "demo", "all"])
    p.add_argument("--data-dir", type=Path, default=Path("data/raw"))
    p.add_argument("--output-dir", type=Path, default=Path("outputs/full"))
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--learning-rate", type=float, default=.001)
    p.add_argument("--latent-dim", type=int, default=64)
    p.add_argument("--base-channels", type=int, default=32)
    p.add_argument("--beta", type=float, default=.001)
    p.add_argument("--kl-warmup-epochs", type=int, default=10)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--num-workers", type=int, default=0)
    p.add_argument("--device", default="auto")
    p.add_argument("--checkpoint-every", type=int, default=5)
    p.add_argument("--max-samples", type=int, default=0, help="Grupos únicos; 0 usa todo el dataset")
    p.add_argument("--threads", type=int, default=min(4, os.cpu_count() or 1))
    p.add_argument("--model", choices=["ae", "vae", "both"], default="both")
    p.add_argument("--image", type=Path, default=Path("assets/external_face.png"))
    p.add_argument("--rescan", action="store_true", help="Reauditar imágenes; invalida caché local")
    return p


def prepare(args):
    args.output_dir.mkdir(parents=True, exist_ok=True)
    cache = args.data_dir / "manifest.csv"
    if cache.exists() and not args.rescan:
        full = pd.read_csv(cache)
        if not all(Path(p).exists() for p in full.path):
            raise ValueError("El caché contiene rutas inexistentes; vuelva a ejecutar con --rescan.")
        invalid = args.data_dir / "invalid_images.json"
        if invalid.exists():
            full.attrs["invalid_images"] = json.loads(invalid.read_text(encoding="utf-8"))
    else:
        full = scan_images(args.data_dir)
        full.to_csv(cache, index=False)
        (args.data_dir / "invalid_images.json").write_text(
            json.dumps(full.attrs.get("invalid_images", []), indent=2), encoding="utf-8")
    run_eda(full, args.output_dir / "eda")
    manifest = split_manifest(full, seed=args.seed, max_samples=args.max_samples or None)
    manifest.to_csv(args.output_dir / "manifest.csv", index=False)
    fingerprint = hashlib.sha256(
        manifest[["sha256", "split"]].sort_values(["sha256", "split"]).to_csv(index=False).encode()
    ).hexdigest()
    (args.output_dir / "data_provenance.json").write_text(json.dumps({
        "sha256": fingerprint, "total_available": len(full), "used": len(manifest),
        "counts": manifest.split.value_counts().to_dict(), "seed": args.seed,
        "max_samples": args.max_samples, "exact_duplicates_grouped": True
    }, indent=2), encoding="utf-8")
    print(manifest.split.value_counts().to_string(), flush=True)
    return manifest


def main():
    args = parser().parse_args()
    if args.threads < 1 or args.max_samples < 0:
        raise ValueError("threads debe ser positivo; max_samples debe ser no negativo.")
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    if args.command == "download":
        print(download_dataset(args.data_dir))
        return
    if args.command == "all" and not any(
        p.suffix.lower() in IMAGE_EXTENSIONS for p in args.data_dir.rglob("*") if p.is_file()
    ):
        download_dataset(args.data_dir)
    manifest_path = args.output_dir / "manifest.csv"
    if args.command in {"prepare", "all"}:
        if any((args.output_dir / kind / "best.pt").exists() for kind in ("ae", "vae")):
            raise FileExistsError("Ya hay pesos en output-dir; use otra carpeta para preservar el experimento.")
        manifest = prepare(args)
    elif args.command != "demo":
        if not manifest_path.exists():
            raise FileNotFoundError("Ejecute prepare antes, o use el comando all.")
        manifest = pd.read_csv(manifest_path)
    if args.command == "prepare":
        return
    kinds = ["ae", "vae"] if args.model == "both" else [args.model]
    config_names = set(TrainConfig.__dataclass_fields__) - {"model_type"}
    if args.command in {"train", "all"}:
        config = {key: getattr(args, key) for key in config_names}
        for kind in kinds:
            if (args.output_dir / kind / "best.pt").exists():
                raise FileExistsError("El experimento ya contiene pesos. Use otro output-dir.")
        provenance_path = args.output_dir / "data_provenance.json"
        provenance = json.loads(provenance_path.read_text(encoding="utf-8")) if provenance_path.exists() else {}
        experiment = {**config, "max_samples": provenance.get("max_samples", args.max_samples),
                      "split_seed": provenance.get("seed"), "data_dir": str(args.data_dir.resolve()),
                      "n_images": len(manifest), "models": kinds, "threads": args.threads}
        (args.output_dir / "experiment.json").write_text(json.dumps(experiment, indent=2), encoding="utf-8")
        train = AnimeFaceDataset(manifest[manifest.split == "train"])
        val = AnimeFaceDataset(manifest[manifest.split == "val"])
        for kind in kinds:
            train_model(train, val, args.output_dir / kind, TrainConfig(model_type=kind, **config))
    if args.command in {"evaluate", "all"}:
        test = AnimeFaceDataset(manifest[manifest.split == "test"])
        device = str(resolve_device(args.device))
        comparison = compare_runs([args.output_dir / k for k in kinds], test,
                                  args.output_dir / "evaluation", args.batch_size, device)
        print(comparison.to_string(index=False))
        if "vae" in kinds and len(test) >= 2:
            model, _ = load_model(args.output_dir / "vae" / "best.pt", device=device)
            plot_latent_analysis(model, test, args.output_dir / "latent", device=device)
    if args.command in {"demo", "all"}:
        if not args.image.exists():
            raise FileNotFoundError(f"No existe {args.image}. Use --image con una imagen externa.")
        external_demo([args.output_dir / k / "best.pt" for k in kinds], args.image,
                      args.output_dir / "external", device=str(resolve_device(args.device)))


if __name__ == "__main__":
    main()
