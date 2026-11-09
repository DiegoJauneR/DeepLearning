"""Copia evidencia ligera de una ejecución a reports/ para versionarla sin datos/pesos."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil

import pandas as pd


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=Path("outputs/local"))
    parser.add_argument("--report-dir", type=Path, default=Path("reports/local"))
    args = parser.parse_args()
    source, destination = args.run_dir, args.report_dir
    destination.mkdir(parents=True, exist_ok=True)
    for directory in ("eda", "evaluation", "latent", "external", "ae", "vae"):
        for path in (source / directory).rglob("*"):
            if path.suffix.lower() not in {".json", ".csv", ".png"}:
                continue
            target = destination / path.relative_to(source)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, target)
    for name in ("experiment.json", "data_provenance.json", "qualitative.md"):
        if (source / name).exists():
            shutil.copy2(source / name, destination / name)
    experiment = json.loads((source / "experiment.json").read_text(encoding="utf-8"))
    provenance = json.loads((source / "data_provenance.json").read_text(encoding="utf-8"))
    comparison = pd.read_csv(source / "evaluation" / "comparison.csv")
    rows = []
    total_seconds = 0.0
    for row in comparison.to_dict("records"):
        kind = row["model"].lower()
        summary = json.loads((source / kind / "summary.json").read_text(encoding="utf-8"))
        seconds = summary["total_seconds"]
        total_seconds += seconds
        rows.append(f'| {row["model"]} | {int(row["best_epoch"])} | {row["mse"]:.6f} | {row["mae"]:.6f} | {row["psnr_mean_db"]:.2f} | {seconds/60:.2f} |')
    text = f'''# Resultados de la ejecución local

Se auditaron **{provenance['total_available']:,} imágenes** del dataset de Kaggle.
El experimento usó **{provenance['used']:,} imágenes**, con partición por contenido
`{provenance['counts']}` y semilla {provenance['seed']}.
Cada modelo entrenó **{experiment['epochs']} épocas**, con dimensión latente
**{experiment['latent_dim']}**, **{experiment['base_channels']} canales base y batch
**{experiment['batch_size']}**. Tiempo de entrenamiento conjunto: **{total_seconds/60:.2f} minutos**.

| Modelo | Mejor época (validación) | MSE test | MAE test | PSNR test (dB) | Minutos |
| --- | --- | --- | --- | --- | --- |
{chr(10).join(rows)}

MSE y MAE se calculan en RGB [0,1]; PSNR es el promedio por imagen.
Los dos modelos usan el mismo test. El mejor checkpoint se elige por MSE de validación.
El entrenamiento usa MSE en [-1,1], cuatro veces la MSE en [0,1].
No se deben comparar directamente las pérdidas totales AE y VAE porque el VAE añade KL.

![Curvas de entrenamiento y validación](evaluation/learning_curves.png)

![Reconstrucción AE](evaluation/ae_reconstructions.png)

![Reconstrucción VAE](evaluation/vae_reconstructions.png)

![Muestras del prior VAE](latent/prior_samples.png)

![Demostración con imagen externa](external/external_reconstruction.png)

## Alcance

Esta ejecución es un experimento sobre una muestra, no entrenamiento del dataset completo.
La comparación de reconstrucción no mide realismo ni asegura ausencia de memorización.
Solo se utilizó una semilla. Los checkpoints y datos permanecen localmente en `outputs/`
y `data/`; estas carpetas se excluyen de Git por su tamaño. El notebook incluye salidas
embebidas y este directorio conserva evidencia ligera.
'''
    if (source / "qualitative.md").exists():
        text += "\n" + (source / "qualitative.md").read_text(encoding="utf-8")
    (destination / "RESULTADOS.md").write_text(text, encoding="utf-8")
    print(destination / "RESULTADOS.md")


if __name__ == "__main__":
    main()
