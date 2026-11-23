"""Dibuja una cara nueva para probar inferencia fuera del dataset (no fotorrealista).

No interviene en entrenamiento ni validación. Se conserva el código de origen
para dejar trazabilidad de que no procede del conjunto de Kaggle.
"""
from pathlib import Path
from PIL import Image, ImageDraw


def main():
    target = Path(__file__).resolve().parents[1] / "assets" / "external_face.png"
    target.parent.mkdir(parents=True, exist_ok=True)
    image = Image.new("RGB", (256, 256), "#e6dff5")
    d = ImageDraw.Draw(image)
    d.ellipse((35, 15, 221, 257), fill="#33335b")
    d.polygon([(77, 236), (109, 209), (146, 209), (182, 236), (204, 256), (53, 256)], fill="#7094be")
    d.rounded_rectangle((110, 185, 147, 236), radius=10, fill="#f5cdb9")
    d.ellipse((63, 47, 196, 218), fill="#ffe1c9", outline="#b77d82", width=2)
    d.polygon([(45, 124), (55, 44), (119, 20), (183, 43), (214, 117),
               (169, 87), (158, 60), (149, 116), (126, 64), (112, 108), (91, 73), (76, 116)], fill="#41416d")
    for x in (84, 148):
        d.ellipse((x, 122, x+29, 157), fill="white", outline="#343049", width=3)
        d.ellipse((x+8, 126, x+24, 154), fill="#5579bb")
        d.ellipse((x+13, 130, x+21, 152), fill="#292947")
        d.ellipse((x+10, 128, x+16, 135), fill="white")
        d.line((x-2, 122, x+30, 122), fill="#343049", width=3)
    d.arc((120, 153, 135, 173), 20, 110, fill="#cc9892", width=2)
    d.arc((112, 175, 149, 194), 0, 180, fill="#ad677e", width=3)
    d.ellipse((76, 167, 101, 176), fill="#f4b6b8")
    d.ellipse((158, 167, 183, 176), fill="#f4b6b8")
    image.save(target)
    print(target)


if __name__ == "__main__":
    main()
