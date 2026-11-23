`external_face.png` es un boceto original creado por `scripts/create_external_example.py`.
No se extrae del dataset ni se utiliza para entrenar, seleccionar pesos o ajustar hiperparámetros.
Sirve para demostrar la reconstrucción de una imagen externa con ambos modelos.
Su estilo simple puede estar fuera de la distribución de las imágenes de entrenamiento;
esta demostración no permite estimar generalización a todas las ilustraciones anime.
Para ensayar otra imagen, utiliza `python -m dreamanime demo --output-dir outputs/local --image ruta/imagen.png`.
