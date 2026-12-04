# Resultados de la ejecución local

Se auditaron **63,565 imágenes** del dataset de Kaggle.
El experimento usó **12,496 imágenes**, con partición por contenido
`{'train': 9990, 'val': 1259, 'test': 1247}` y semilla 42.
Cada modelo entrenó **20 épocas**, con dimensión latente
**32**, **16 canales base y batch
**64**. Tiempo de entrenamiento conjunto: **14.34 minutos**.

| Modelo | Mejor época (validación) | MSE test | MAE test | PSNR test (dB) | Minutos |
| --- | --- | --- | --- | --- | --- |
| AE | 19 | 0.020007 | 0.102582 | 17.23 | 7.39 |
| VAE | 19 | 0.021095 | 0.106984 | 16.97 | 6.95 |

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

### Observaciones de la ejecución local

**Datos.** Se comprobaron 63.565 JPEG RGB legibles, con 41.522 contenidos únicos y 22.043 copias exactas adicionales. Las dimensiones originales van de 25 a 220 píxeles por eje (mediana 91); la conversión a 64×64 es necesaria. El mosaico muestra distintos colores de cabello y ojos, flequillos, gafas, encuadres y expresiones. No hay etiquetas para cuantificar estas categorías. La muestra contiene 8.192 grupos únicos y 12.496 archivos: 9.990 de entrenamiento, 1.259 de validación y 1.247 de prueba. Las copias permanecen juntas; su repetición dentro de cada partición puede dar más peso a ciertos rostros.

**Reconstrucción y estabilidad.** El AE obtiene MSE de test 0,020007 y PSNR 17,23 dB; el VAE, 0,021095 y 16,97 dB. El AE reconstruye mejor según estas medidas, sin que esto implique superioridad generativa. Ambos mejores checkpoints corresponden a la época 19. Las curvas muestran descenso inicial fuerte y posterior estabilización con oscilaciones pequeñas. El AE mantiene una brecha entre entrenamiento y validación, compatible con sobreajuste moderado. El aumento de pérdida total del VAE durante el calentamiento coincide con el aumento de beta y no se interpreta por sí solo como divergencia. La KL de validación en su mejor checkpoint es 26,40; no hay evidencia de un posterior completamente colapsado, pero este indicador no descarta dimensiones latentes poco utilizadas.

**Generación.** En las 32 muestras del prior del VAE se reconocen formas de rostro y cambios de cabello rubio, castaño, rojizo, oscuro y azulado; hay variaciones de contorno e inclinación. Se pierden detalles de ojos, boca y mechones, y predominan rostros frontales similares. El propósito generativo se cumple de forma básica, con nitidez y diversidad limitadas. La varianza media de píxel generada es 0,0320 frente a 0,0569 en las 256 imágenes de referencia; es un diagnóstico descriptivo y no una prueba de cobertura de modos o realismo.

**Espacio latente.** En el recorrido mostrado, z[1] modifica especialmente la intensidad y el tono del cabello, y z[3] altera suavemente contorno y posición aparente de los rasgos. z[0] y z[2] producen cambios menores en esta imagen. Estos efectos locales no establecen una correspondencia semántica universal. Las primeras dos componentes PCA explican aproximadamente 14,17 % de la variación: la proyección omite gran parte de la estructura latente.

**Imagen externa.** Ambos modelos conservan parte del contorno y del cabello oscuro del boceto, pero desdibujan fuertemente ojos y boca. La demostración funciona técnicamente y evidencia una reconstrucción externa deficiente; no valida generalización fuera del dataset.

**Conclusión.** Esta ejecución de 20 épocas en CPU permite comparar AE y VAE con resultados reales. El AE es más preciso para reconstrucción; el VAE aporta muestreo desde un prior continuo, con rostros reconocibles pero poco nítidos. No se ha demostrado convergencia con todos los datos, ausencia de memorización ni calidad de producción. Una extensión debe evaluar varias semillas y mayor capacidad usando validación para decidir ajustes, reservando un nuevo test si se repite selección de hiperparámetros.
