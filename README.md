# DreamAnime: Autoencoder y Variational Autoencoder

Proyecto de visión por computadora para reconstruir rostros de anime y generar nuevas muestras con **PyTorch**. La entrega principal es [`notebooks/DreamAnime.ipynb`](notebooks/DreamAnime.ipynb): contiene la explicación, el análisis exploratorio, la configuración de los experimentos y las figuras y métricas obtenidas al ejecutarlo.

Se comparan dos redes convolucionales con el mismo tamaño de entrada y capacidad base: un **Autoencoder (AE)**, orientado a reconstrucción y compresión, y un **Variational Autoencoder (VAE)**, que incorpora un prior normal para permitir muestreo de nuevos rostros. El código del proyecto está separado del notebook para facilitar su lectura, prueba y reutilización.

La entrega incluye el notebook ejecutado y un [informe con figuras y resultados](reports/local/RESULTADOS.md). Se entrenaron ambos modelos durante 20 épocas en CPU sobre 12.496 archivos (8.192 contenidos únicos), en aproximadamente 14,34 minutos en total. En las 1.247 imágenes de prueba, el AE obtuvo MSE **0,020007** y el VAE **0,021095** en RGB [0,1]. Las muestras generadas son reconocibles pero borrosas; el informe documenta también la reconstrucción deficiente del boceto externo. Este experimento utiliza una muestra del dataset, no el conjunto completo.

## Instalación

Se requiere Python 3.11 o 3.12. Desde la raíz del repositorio:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m ipykernel install --user --name dreamanime --display-name "Python (DreamAnime)"
```

En Linux o macOS, activa el entorno con `source .venv/bin/activate`. La ejecución selecciona CUDA si está disponible y utiliza CPU en caso contrario. Para una ejecución extensa, utiliza una GPU y una distribución de PyTorch compatible con su controlador.

## Ejecución

El dataset utilizado es [Anime Face Dataset de splcher en Kaggle](https://www.kaggle.com/datasets/splcher/animefacedataset), el vínculo indicado en el enunciado. Se obtiene de su origen; los datos descargados y los pesos no forman parte del código versionado. El conteo real de archivos válidos se calcula durante el EDA y puede diferir del número indicado en el PDF.

Para ejecutar el flujo completo con 30 épocas por modelo:

```powershell
python -m dreamanime all --data-dir data/raw --output-dir outputs/full --epochs 30
```

Para verificar primero el flujo en una muestra pequeña:

```powershell
python -m dreamanime all --data-dir data/raw --output-dir outputs/smoke --max-samples 256 --epochs 1 --base-channels 8 --latent-dim 16
```

Esta prueba corta comprueba la ejecución; sus resultados no demuestran convergencia ni calidad generativa. Si la descarga automática no está disponible, descarga y descomprime el dataset desde Kaggle dentro de `data/raw`, conservando sus imágenes.

Para consultar y ejecutar la entrega:

```powershell
jupyter lab notebooks/DreamAnime.ipynb
```

El notebook abre `outputs/local` por defecto y lee la configuración registrada del experimento. Puedes seleccionar otro experimento ya ejecutado antes de abrir Jupyter:

```powershell
$env:DREAMANIME_OUTPUT_DIR = "outputs/full"
jupyter lab notebooks/DreamAnime.ipynb
```

Al encontrar pesos, manifiesto y trazabilidad compatibles, carga los resultados existentes. Reutiliza la evaluación de test guardada cuando sus modelos, particiones y artefactos coinciden. Si no hay pesos, entrena con la configuración mostrada y registra el experimento y su firma de datos. `DREAMANIME_RUN_TRAINING=1` inicia un entrenamiento en una carpeta nueva; se rechaza sobrescribir una carpeta con checkpoints. También se pueden definir `DREAMANIME_DATA_DIR`, `DREAMANIME_EPOCHS`, `DREAMANIME_MAX_SAMPLES`, `DREAMANIME_BASE_CHANNELS` y `DREAMANIME_LATENT_DIM`. Un máximo de muestras igual a `0` utiliza todo el conjunto válido; un valor positivo limita los grupos de duplicados exactos, por lo que la cantidad de imágenes puede ser ligeramente mayor.

## Entrega local

La configuración de la entrega local es **8.192 grupos de imágenes idénticas, 20 épocas por modelo, dimensión latente 32, 16 canales base y CPU con 4 hilos**. Es un experimento con una muestra del dataset. El notebook presenta el conteo efectivo, métricas, tiempos y figuras producidos al ejecutar esa configuración; no se anticipan cifras de rendimiento. La revisión visual de los resultados se conserva en `outputs/local/qualitative.md` y se incorpora al notebook cuando está disponible.

Para reproducir esa configuración en una carpeta nueva:

```powershell
python -m dreamanime all --data-dir data/raw --output-dir outputs/reproduction --max-samples 8192 --epochs 20 --base-channels 16 --latent-dim 32 --threads 4
```

El entrenamiento con el dataset completo permanece disponible mediante el comando anterior que usa `outputs/full`. Su mayor presupuesto permite estudiar la evolución durante más épocas, pero tampoco garantiza por sí solo calidad generativa.

## Qué incluye

| Requisito | Implementación y evidencia |
| --- | --- |
| EDA (10 puntos) | Conteo real, resolución, formato, canales, duplicados, mosaico de imágenes y distribuciones de color, brillo y saturación. |
| Preprocesamiento (5 puntos) | Conversión RGB, redimensionado a 64 × 64, valores en `[-1, 1]`, particiones reproducibles train/val/test y control de duplicados exactos. |
| Arquitecturas (20 puntos) | Fundamento de AE y VAE, descripción de capas convolucionales y lineales, dimensiones, activaciones, pérdida y optimizador. |
| Framework (30 puntos) | Modelos PyTorch reutilizables, hiperparámetros explícitos, semillas y selección del dispositivo. |
| Entrenamiento (20 puntos) | Entorno, tiempos, iteraciones, historias CSV/JSON y checkpoints mejor, último e intermedios. |
| Evaluación (10 puntos) | Curvas train/val, reconstrucciones, muestras VAE, MSE/MAE/PSNR sobre test, estabilidad y análisis latente. |
| Análisis (5 puntos) | Comparación basada en las métricas calculadas, límites del realismo y la variedad, interpolación y demostración externa. |

`dreamanime/` contiene datos, modelos, entrenamiento, evaluación y CLI. `tests/` verifica las propiedades fundamentales del flujo. `assets/external_face.png` es una ilustración nueva y deliberadamente sencilla, ajena al dataset, que permite comprobar la reconstrucción fuera de muestra. No sustituye una evaluación de generalización sobre imágenes reales de otra fuente.

## Metodología y alcance de las conclusiones

Las particiones se fijan antes del entrenamiento y agrupan los duplicados exactos mediante SHA-256. Ambos modelos comparten esas particiones. Los checkpoints se seleccionan por MSE de validación; el test queda reservado para la comparación final. Los posibles duplicados perceptuales o personajes repetidos no quedan eliminados por este mecanismo y pueden favorecer los resultados.

La salida usa `Tanh`, compatible con píxeles en `[-1, 1]`. Para MSE, MAE y PSNR de evaluación se convierten ambas imágenes a `[0, 1]`; por eso no deben compararse directamente esas cifras con la MSE de entrenamiento. La KL del VAE se informa por separado, con calentamiento gradual de su peso. La reconstrucción de validación y test usa la media latente para obtener una comparación determinista.

El AE es una referencia de reconstrucción: no presupone que vectores normales aleatorios correspondan a rostros válidos. El VAE permite muestrear de su prior, pero un buen error de reconstrucción no garantiza realismo, diversidad ni ausencia de memorización. Las figuras, la KL, los recorridos latentes y las métricas deben interpretarse conjuntamente. No se presentan FID ni puntuaciones perceptuales sin una implementación y una referencia apropiadas.

El dataset no aporta anotaciones verificadas de género, expresión o estilo. El EDA muestra características observables y distribuciones de color; no inventa etiquetas semánticas ni atribuye identidad de género a partir de la apariencia. La cantidad de muestras, la duración y la calidad alcanzada se documentan con los resultados reales de cada ejecución. Para una entrega académica, revisa las imágenes y explica las limitaciones del experimento mostrado, especialmente si se utilizó una muestra o pocas épocas.

## Verificación y regeneración

```powershell
python -m pytest -q
python scripts/build_notebook.py
python scripts/execute_notebook.py --output-dir outputs/local
python scripts/export_results.py --run-dir outputs/local
```

El segundo comando regenera la estructura del notebook y borra sus salidas anteriores. Ejecuta y guarda después el notebook para conservar sus resultados. El proyecto no requiere servicios externos para entrenar una vez descargadas las imágenes.

`requirements-tested.txt` registra las versiones directas comprobadas en esta ejecución CPU. Los checkpoints están en `outputs/local/ae` y `outputs/local/vae`; permanecen en el repositorio local y se excluyen de Git junto con los datos. `reports/local` y el notebook conservan la evidencia que puede versionarse.

## Referencias

- Hinton, G. E. y Salakhutdinov, R. R. (2006). *Reducing the Dimensionality of Data with Neural Networks*. [DOI: 10.1126/science.1127647](https://doi.org/10.1126/science.1127647).
- Kingma, D. P. y Welling, M. (2013/2014). *Auto-Encoding Variational Bayes*. [arXiv:1312.6114](https://arxiv.org/abs/1312.6114).
- splcher. *Anime Face Dataset*. [Kaggle](https://www.kaggle.com/datasets/splcher/animefacedataset).
