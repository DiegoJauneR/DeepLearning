"""Ejecuta el notebook con el Python actual sin registrar kernels globales.

Uso: python scripts/execute_notebook.py --output-dir outputs/local
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

import nbformat
from nbclient import NotebookClient
from jupyter_client import AsyncKernelManager
from jupyter_client.kernelspec import KernelSpecManager


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", default="outputs/local")
    parser.add_argument("--timeout", type=int, default=7200, help="Tiempo máximo por celda, en segundos")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    temporary = root / "tmp" / "jupyter"
    temporary.mkdir(parents=True, exist_ok=True)
    for variable in ("TEMP", "TMP", "JUPYTER_RUNTIME_DIR", "IPYTHONDIR"):
        os.environ[variable] = str(temporary)
    os.environ["MPLCONFIGDIR"] = str(root / "tmp" / "matplotlib")
    os.environ["DREAMANIME_OUTPUT_DIR"] = args.output_dir
    kernel_dir = temporary / "kernels" / "dreamanime"
    kernel_dir.mkdir(parents=True, exist_ok=True)
    (kernel_dir / "kernel.json").write_text(json.dumps({
        "argv": [sys.executable, "-m", "ipykernel_launcher", "-f", "{connection_file}"],
        "display_name": "Python (DreamAnime)", "language": "python"
    }), encoding="utf-8")
    kernel_manager = AsyncKernelManager(
        kernel_name="dreamanime",
        kernel_spec_manager=KernelSpecManager(kernel_dirs=[str(kernel_dir.parent)]),
    )
    path = root / "notebooks" / "DreamAnime.ipynb"
    notebook = nbformat.read(path, as_version=4)
    def progress(cell, cell_index, **kwargs):
        if cell.cell_type == "code":
            print(f"Ejecutando celda {cell_index + 1}/{len(notebook.cells)}", flush=True)
    client = NotebookClient(notebook, km=kernel_manager, timeout=args.timeout,
                            resources={"metadata": {"path": str(root)}},
                            on_cell_start=progress)
    try:
        client.execute(cleanup_kc=True)
    finally:
        nbformat.write(notebook, path)
    print(f"Notebook ejecutado y guardado: {path}")


if __name__ == "__main__":
    main()
