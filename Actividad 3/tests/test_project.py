"""Pruebas pequeñas con datos sintéticos, sin descargar datasets ni usar GPU.

Ejecutar desde la raíz: python -m unittest discover -s tests -v
"""

from __future__ import annotations

import json
import io
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from PIL import Image
import torch

from dreamanime import __main__ as cli
from dreamanime.data import AnimeFaceDataset, download_dataset, scan_images, split_manifest
from dreamanime.evaluation import compare_runs, evaluate_model, external_demo, plot_latent_analysis
from dreamanime.models import build_model
from dreamanime.training import TrainConfig, load_model, loss_components, train_model


class ConstantModel(torch.nn.Module):
    model_type = "ae"

    def forward(self, images):
        return torch.zeros_like(images)


class PosteriorMeanModel(torch.nn.Module):
    model_type = "vae"

    def encode(self, images):
        return images, torch.zeros_like(images)

    def decode(self, mu):
        return mu

    def forward(self, images):
        raise AssertionError("La evaluación del VAE debe decodificar mu directamente.")


class ProjectTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.previous_threads = torch.get_num_threads()
        torch.set_num_threads(1)
        # Mantiene toda escritura de pruebas dentro del repositorio, también
        # cuando el directorio temporal del sistema pertenece a un sandbox.
        cls.temp_root = Path(__file__).resolve().parents[1] / "tmp" / "tests"
        cls.temp_root.mkdir(parents=True, exist_ok=True)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.previous_threads)

    def test_architectures_and_vae_gradients(self):
        images = torch.rand(2, 3, 64, 64) * 2 - 1
        for kind in ("ae", "vae"):
            with self.subTest(model=kind):
                model = build_model(kind, latent_dim=5, base_channels=4)
                model.train()
                loss, mse, kl, reconstruction = loss_components(model, images, beta=0.001)
                self.assertEqual(tuple(reconstruction.shape), tuple(images.shape))
                self.assertGreaterEqual(float(reconstruction.detach().min()), -1)
                self.assertLessEqual(float(reconstruction.detach().max()), 1)
                self.assertTrue(torch.isfinite(loss))
                self.assertGreaterEqual(float(kl.detach()), -1e-6)
                loss.backward()
                gradients = [parameter.grad for parameter in model.parameters()]
                self.assertTrue(all(gradient is not None and torch.isfinite(gradient).all() for gradient in gradients))
                if kind == "vae":
                    self.assertGreater(float(model.to_mu.weight.grad.abs().sum()), 0)
                    self.assertGreater(float(model.to_logvar.weight.grad.abs().sum()), 0)
                    mu, logvar = model.encode(images)
                    self.assertEqual(tuple(mu.shape), (2, 5))
                    self.assertEqual(tuple(logvar.shape), (2, 5))
                    model.eval()
                    with torch.inference_mode():
                        first = model(images)[0]
                        second = model(images)[0]
                    torch.testing.assert_close(first, second, rtol=0, atol=0)

    def test_reject_incompatible_input_shape(self):
        model = build_model("ae", latent_dim=4, base_channels=4)
        with self.assertRaises(ValueError):
            model(torch.zeros(2, 3, 32, 32))

    def test_dataset_rgb_resize_and_normalization(self):
        with tempfile.TemporaryDirectory(dir=self.temp_root) as directory:
            root = Path(directory)
            black, white, gray = root / "black.png", root / "white.png", root / "gray.png"
            Image.new("RGB", (32, 96), (0, 0, 0)).save(black)
            Image.new("RGBA", (80, 20), (255, 255, 255, 255)).save(white)
            Image.new("L", (10, 10), 128).save(gray)
            frame = pd.DataFrame({"path": [str(black), str(white), str(gray)]})
            dataset = AnimeFaceDataset(frame, image_size=64)
            self.assertEqual(tuple(dataset[0].shape), (3, 64, 64))
            self.assertEqual(dataset[0].dtype, torch.float32)
            torch.testing.assert_close(dataset[0], -torch.ones(3, 64, 64))
            torch.testing.assert_close(dataset[1], torch.ones(3, 64, 64))
            torch.testing.assert_close(dataset[2][0], dataset[2][1])
            self.assertAlmostEqual(float(dataset[2].mean()), 128 / 127.5 - 1, places=6)

    def test_split_reproducible_and_duplicate_content_stays_together(self):
        # Cada contenido aparece dos veces: las rutas cambian, los píxeles no.
        frame = pd.DataFrame({
            "path": [f"image_{i}.png" for i in range(60)],
            "sha256": [f"content_{i // 2:02d}" for i in range(60)],
        })
        first = split_manifest(frame, seed=42)
        second = split_manifest(frame, seed=42)
        pd.testing.assert_frame_equal(first, second)
        self.assertEqual(len(first), len(frame))
        self.assertEqual(set(first["split"]), {"train", "val", "test"})
        self.assertTrue((first.groupby("sha256")["split"].nunique() == 1).all())
        self.assertTrue(first["path"].is_unique)
        different = split_manifest(frame, seed=17)
        mapping = first.set_index("path")["split"].sort_index()
        other_mapping = different.set_index("path")["split"].sort_index()
        self.assertFalse(mapping.equals(other_mapping))

    def test_split_rejects_invalid_fractions_and_too_few_unique_images(self):
        frame = pd.DataFrame({"path": [f"{i}.png" for i in range(10)], "sha256": [str(i) for i in range(10)]})
        for train_fraction, val_fraction in ((0, .1), (-.1, .1), (1, .1), (.8, 0), (.8, -.1), (.8, .2), (.8, .3), (float("nan"), .1), (.8, float("inf"))):
            with self.subTest(train_fraction=train_fraction, val_fraction=val_fraction):
                with self.assertRaises(ValueError):
                    split_manifest(frame, train_fraction=train_fraction, val_fraction=val_fraction)
        # Muchas rutas no bastan si solo hay dos contenidos únicos.
        duplicates = frame.assign(sha256=[str(i % 2) for i in range(len(frame))])
        with self.assertRaisesRegex(ValueError, "tres"):
            split_manifest(duplicates)
        with self.assertRaises(ValueError):
            split_manifest(frame, max_samples=2)

    def test_cli_prepare_preserves_manifest_when_checkpoints_exist(self):
        with tempfile.TemporaryDirectory(dir=self.temp_root) as directory:
            root = Path(directory)
            output = root / "experiment"
            checkpoint = output / "ae" / "best.pt"
            checkpoint.parent.mkdir(parents=True)
            checkpoint.write_bytes(b"checkpoint existente: no cargar ni reemplazar")
            manifest = output / "manifest.csv"
            original = b"path,sha256,split\noriginal.png,abc,train\n"
            manifest.write_bytes(original)
            argv = ["dreamanime", "prepare", "--data-dir", str(root / "unused-data"), "--output-dir", str(output), "--rescan"]
            with patch("sys.argv", argv), patch("dreamanime.__main__.scan_images") as scan, patch("dreamanime.__main__.torch.set_num_threads"), patch("dreamanime.__main__.torch.set_num_interop_threads"):
                with self.assertRaises(FileExistsError):
                    cli.main()
                scan.assert_not_called()
            self.assertEqual(manifest.read_bytes(), original)
            self.assertEqual(checkpoint.read_bytes(), b"checkpoint existente: no cargar ni reemplazar")
            self.assertFalse((output / "eda").exists())

    def test_download_extraction_preserves_existing_images_without_network(self):
        with tempfile.TemporaryDirectory(dir=self.temp_root) as directory:
            destination = Path(directory) / "raw"
            existing = destination / "images" / "face.png"
            existing.parent.mkdir(parents=True)
            Image.new("RGB", (12, 12), (20, 40, 60)).save(existing)
            original = existing.read_bytes()
            replacement = io.BytesIO()
            Image.new("RGB", (12, 12), (200, 100, 50)).save(replacement, format="PNG")
            alternate_bytes = replacement.getvalue()
            self.assertNotEqual(original, alternate_bytes)
            with zipfile.ZipFile(destination / "animefacedataset.zip", "w") as archive:
                archive.writestr("images/face.png", alternate_bytes)
                archive.writestr("images/new_face.png", alternate_bytes)
            with patch("dreamanime.data.urllib.request.urlopen") as network:
                result = download_dataset(destination)
                network.assert_not_called()
            self.assertEqual(result, destination.resolve())
            self.assertEqual(existing.read_bytes(), original)
            self.assertEqual((destination / "images" / "new_face.png").read_bytes(), alternate_bytes)
            self.assertTrue((destination / "download.json").is_file())

    def test_scan_records_real_format_and_hash(self):
        with tempfile.TemporaryDirectory(dir=self.temp_root) as directory:
            root = Path(directory)
            source = root / "one.png"
            duplicate = root / "two.png"
            Image.new("RGB", (48, 30), (20, 40, 60)).save(source)
            duplicate.write_bytes(source.read_bytes())
            manifest = scan_images(root)
            self.assertEqual(len(manifest), 2)
            self.assertEqual(manifest["sha256"].nunique(), 1)
            self.assertEqual(set(manifest["width"]), {48})
            self.assertEqual(set(manifest["height"]), {30})
            self.assertEqual(set(manifest["channels"]), {3})

    def test_metrics_scale_and_uneven_final_batch(self):
        # Valor 0 del modelo equivale a gris 0.5, no a negro, en [0,1].
        dataset = [torch.full((3, 64, 64), float(value)) for value in (-1, 0, 1)]
        metrics = evaluate_model(ConstantModel(), dataset, batch_size=2)
        self.assertEqual(metrics["n_images"], 3)
        self.assertAlmostEqual(metrics["mse"], 1 / 6, places=6)
        self.assertAlmostEqual(metrics["mae"], 1 / 3, places=6)
        self.assertAlmostEqual(metrics["psnr_mean_db"], (120 - 20 * np.log10(0.25)) / 3, places=4)
        identity = evaluate_model(PosteriorMeanModel(), dataset, batch_size=2)
        self.assertEqual(identity["mse"], 0)
        self.assertEqual(identity["psnr_mean_db"], 120)
        with self.assertRaises(ValueError):
            evaluate_model(ConstantModel(), [])

    def test_training_checkpoint_roundtrip_and_logs(self):
        generator = torch.Generator().manual_seed(7)
        train = [torch.rand(3, 64, 64, generator=generator) * 2 - 1 for _ in range(3)]
        validation = [torch.rand(3, 64, 64, generator=generator) * 2 - 1 for _ in range(2)]
        with tempfile.TemporaryDirectory(dir=self.temp_root) as directory:
            for kind in ("ae", "vae"):
                with self.subTest(model=kind):
                    output = Path(directory) / kind
                    config = TrainConfig(model_type=kind, epochs=1, batch_size=2, latent_dim=4, base_channels=4, checkpoint_every=1, device="cpu")
                    summary = train_model(train, validation, output, config)
                    self.assertEqual(summary["best_epoch"], 1)
                    for filename in ("best.pt", "last.pt", "epoch_0001.pt", "history.csv", "summary.json", "environment.json"):
                        self.assertTrue((output / filename).is_file(), filename)
                    model, checkpoint = load_model(output / "best.pt")
                    self.assertFalse(model.training)
                    self.assertTrue(checkpoint["optimizer_state_dict"]["state"])
                    history = pd.read_csv(output / "history.csv")
                    self.assertEqual(int(history.iloc[0]["train_iterations"]), 2)
                    self.assertEqual(int(history.iloc[0]["validation_iterations"]), 1)
                    self.assertTrue(np.isfinite(history.select_dtypes("number").to_numpy()).all())
                    self.assertEqual(json.loads((output / "summary.json").read_text(encoding="utf-8"))["epochs"], 1)
                    images = torch.stack(validation)
                    reloaded, _ = load_model(output / "best.pt")
                    with torch.inference_mode():
                        a, b = model(images), reloaded(images)
                    if kind == "vae":
                        a, b = a[0], b[0]
                    torch.testing.assert_close(a, b, rtol=0, atol=0)
                    self.assertTrue(np.isfinite(evaluate_model(model, validation)["mse"]))
            # Comprueba integración real entre checkpoints y artefactos finales.
            runs = [Path(directory) / kind for kind in ("ae", "vae")]
            comparison = compare_runs(runs, validation, Path(directory) / "evaluation", batch_size=1)
            self.assertEqual(set(comparison["model"]), {"AE", "VAE"})
            self.assertEqual(set(comparison["n_images"]), {len(validation)})
            latent = plot_latent_analysis(model, validation, Path(directory) / "latent")
            self.assertEqual(set(latent["paths"]), {"pca", "interpolation", "samples", "traversal"})
            for path in latent["paths"].values():
                with Image.open(path) as image:
                    self.assertEqual(image.format, "PNG")
            external = Path(directory) / "external.png"
            Image.new("RGB", (90, 60), (100, 150, 200)).save(external)
            demo = external_demo([run / "best.pt" for run in runs], external, Path(directory) / "external")
            self.assertTrue(demo.is_file())


if __name__ == "__main__":
    unittest.main()
