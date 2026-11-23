"""Descarga Dogs vs. Cats y extrae sus archivos en dataset/."""
from pathlib import Path
from zipfile import ZipFile

import kagglehub
from kagglehub.exceptions import UnauthenticatedError


def main():
    destination = Path(__file__).resolve().parent / "dataset"
    destination.mkdir(parents=True, exist_ok=True)
    try:
        kagglehub.competition_download("dogs-vs-cats", output_dir=str(destination))
    except UnauthenticatedError:
        print("Inicia sesion en Kaggle y acepta las reglas de Dogs vs. Cats.")
        kagglehub.login()
        kagglehub.competition_download("dogs-vs-cats", output_dir=str(destination))

    extracted = set()
    while True:
        archives = [p for p in destination.rglob("*.zip") if p not in extracted]
        if not archives:
            break
        for archive in archives:
            print(f"Descomprimiendo {archive.name}...", flush=True)
            with ZipFile(archive) as zipped:
                for member in zipped.infolist():
                    target = (archive.parent / member.filename).resolve()
                    if not target.is_relative_to(destination.resolve()):
                        raise ValueError(f"Ruta ZIP fuera de dataset: {member.filename}")
                zipped.extractall(archive.parent)
            extracted.add(archive)

    for name in ("train", "test1"):
        folder = destination / name
        print(f"{name}: {sum(1 for _ in folder.glob('*.jpg'))} imagenes")
    print(f"Dataset disponible en: {destination}")


if __name__ == "__main__":
    main()


