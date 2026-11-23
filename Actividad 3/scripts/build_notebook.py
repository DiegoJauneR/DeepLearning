"""Build the Spanish, reproducible DreamAnime deliverable (without execution)."""

from __future__ import annotations

import json
from pathlib import Path
import textwrap


def build_notebook() -> dict:
    cells = []

    def markdown(source: str) -> None:
        cells.append({"cell_type": "markdown", "metadata": {}, "source": textwrap.dedent(source).strip() + "\n"})

    def code(source: str) -> None:
        cells.append({"cell_type": "code", "metadata": {}, "execution_count": None,
                      "outputs": [], "source": textwrap.dedent(source).strip() + "\n"})

    markdown(r"""
    # DreamAnime: reconstrucción y generación de rostros de anime

    **Electivo Profesional: Deep Learning · Proyecto de visión por computadora**

    Este experimento compara un **Autoencoder convolucional (AE)** con un **Variational
    Autoencoder convolucional (VAE)**. El AE aprende a comprimir y reconstruir rostros;
    el VAE regulariza su espacio latente para poder generar nuevas muestras a partir
    de una distribución normal. La comparación utiliza los mismos datos y particiones.

    La entrega sigue los siete apartados del enunciado. Las tablas, las imágenes y las
    conclusiones numéricas se calculan a partir de los datos y pesos de esta ejecución.
    Una ejecución corta o con una muestra del dataset se identifica expresamente;
    no constituye evidencia de convergencia del experimento completo.

    **Fuente:** [Anime Face Dataset, splcher/Kaggle](https://www.kaggle.com/datasets/splcher/animefacedataset).
    El tamaño y formato reales se verifican en el EDA, sin asumir el conteo del enunciado.
    """)

    markdown("""
    ## 0. Entorno y configuración reproducible

    Ejecutar las celdas en orden desde un entorno con `requirements.txt` instalado.
    El código fuente está en `dreamanime/`. La semilla controla la partición y el
    entrenamiento; las operaciones y versiones de hardware pueden introducir pequeñas
    diferencias entre plataformas. El entrenamiento registra el dispositivo y los tiempos.

    Para GPU se utiliza CUDA si está disponible. El tamaño predeterminado es 64 × 64,
    con batch de 64. Por defecto se abre la entrega local en `outputs/local` y se lee
    su configuración registrada. La ejecución local utiliza 8.192 grupos de imágenes
    idénticas, 20 épocas, 16 canales base y dimensión latente 32, sobre CPU con 4 hilos.
    Las variables de entorno permiten seleccionar otro experimento. Para entrenar
    desde cero se debe utilizar una carpeta nueva; los valores generales de respaldo
    son 30 épocas, 32 canales base y dimensión latente 64.
    """)
    code("""
    from pathlib import Path
    import os, sys, json, hashlib, inspect
    from dataclasses import asdict
    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt
    import torch
    from IPython.display import display, Markdown, Image

    ROOT = Path.cwd().resolve()
    if ROOT.name == 'notebooks':
        ROOT = ROOT.parent
    if not (ROOT / 'dreamanime').is_dir():
        raise RuntimeError('Abre el notebook desde la raíz del repositorio o desde notebooks/.')
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))

    from dreamanime.data import download_dataset, scan_images, split_manifest, AnimeFaceDataset, run_eda
    from dreamanime.models import build_model, Autoencoder, VariationalAutoencoder
    from dreamanime.training import TrainConfig, train_model, load_model, loss_components
    from dreamanime.evaluation import compare_runs, plot_latent_analysis, external_demo

    def project_path(value):
        path = Path(value)
        return (path if path.is_absolute() else ROOT / path).resolve()

    DATA_DIR = project_path(os.getenv('DREAMANIME_DATA_DIR', 'data/raw'))
    OUTPUT_DIR = project_path(os.getenv('DREAMANIME_OUTPUT_DIR', 'outputs/local'))
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    RUN_TRAINING = os.getenv('DREAMANIME_RUN_TRAINING', '0') == '1'
    existing_checkpoints = [p for kind in ('ae', 'vae') for p in (OUTPUT_DIR / kind).glob('*.pt')]
    if RUN_TRAINING and existing_checkpoints:
        raise FileExistsError('Esta carpeta ya contiene checkpoints. Usa un DREAMANIME_OUTPUT_DIR nuevo para entrenar.')
    if existing_checkpoints and not all((OUTPUT_DIR / name).is_file() for name in ('manifest.csv', 'data_provenance.json')):
        raise ValueError('Falta la trazabilidad de los checkpoints. Usa una carpeta nueva para un experimento verificable.')
    saved_settings = {}
    if not RUN_TRAINING and (OUTPUT_DIR / 'experiment.json').exists():
        saved_settings = json.loads((OUTPUT_DIR / 'experiment.json').read_text(encoding='utf-8'))

    def option(name, default, convert):
        value = os.getenv('DREAMANIME_' + name.upper(), saved_settings.get(name, default))
        return convert(default if value is None else value)

    SETTINGS = dict(
        epochs=option('epochs', 30, int), batch_size=option('batch_size', 64, int),
        learning_rate=option('learning_rate', 0.001, float),
        latent_dim=option('latent_dim', 64, int), base_channels=option('base_channels', 32, int),
        beta=option('beta', 0.001, float), kl_warmup_epochs=option('kl_warmup_epochs', 10, int),
        seed=option('seed', 42, int), num_workers=option('num_workers', 0, int),
        device=option('device', 'auto', str), checkpoint_every=option('checkpoint_every', 5, int),
    )
    MAX_SAMPLES = option('max_samples', 0, int) or None
    DEVICE = ('cuda' if torch.cuda.is_available() else 'cpu') if SETTINGS['device'] == 'auto' else SETTINGS['device']
    torch.set_num_threads(min(4, os.cpu_count() or 1))
    print('PyTorch:', torch.__version__, '| dispositivo:', DEVICE)
    print('Datos:', DATA_DIR, '\\nResultados:', OUTPUT_DIR)
    display(pd.Series({**SETTINGS, 'max_samples': MAX_SAMPLES or 'todos'}, name='Configuración').to_frame())
    """)

    markdown("""
    ## 1. Análisis exploratorio de datos (10 puntos)

    Se inspeccionan las imágenes válidas antes de normalizarlas: cantidad, formato,
    resolución, canales y duplicados exactos. El mosaico permite observar variación
    de peinados, paletas, encuadres y expresiones; los histogramas resumen color,
    brillo y saturación. Son descriptores visuales, no etiquetas de identidad o estilo.

    El dataset no aporta etiquetas semánticas verificadas. Por ello no se asignan
    categorías de género, estilo o expresión automáticamente ni se inventa una
    distribución de esas categorías. La inspección visual es cualitativa y no permite
    afirmar representatividad de toda la población de personajes de anime.
    """)
    code("""
    image_extensions = {'.jpg', '.jpeg', '.png', '.webp', '.bmp'}
    if not DATA_DIR.exists() or not any(p.suffix.lower() in image_extensions for p in DATA_DIR.rglob('*')):
        DATA_DIR = Path(download_dataset(DATA_DIR))
    scan_cache = DATA_DIR / 'manifest.csv'
    if scan_cache.exists():
        full_manifest = pd.read_csv(scan_cache)
        # El caché debe apuntar a imágenes presentes; si se trasladó el repositorio, se vuelve a inspeccionar.
        if not all(Path(p).is_file() for p in full_manifest['path']):
            full_manifest = scan_images(DATA_DIR)
        elif (DATA_DIR / 'invalid_images.json').is_file():
            full_manifest.attrs['invalid_images'] = json.loads((DATA_DIR / 'invalid_images.json').read_text(encoding='utf-8'))
    else:
        full_manifest = scan_images(DATA_DIR)
    if full_manifest.empty:
        raise ValueError('No se encontraron imágenes válidas en el dataset.')
    full_manifest.to_csv(OUTPUT_DIR / 'full_manifest.csv', index=False)
    eda_summary = run_eda(full_manifest, OUTPUT_DIR / 'eda')
    display(pd.Series(eda_summary, name='Valor').to_frame())
    display(full_manifest[['width', 'height', 'channels', 'mode', 'format']].value_counts().rename('cantidad').reset_index().head(15))
    print('Imágenes válidas:', len(full_manifest))
    print('Hashes únicos:', full_manifest['sha256'].nunique())
    print('Duplicados exactos adicionales:', len(full_manifest) - full_manifest['sha256'].nunique())
    for name in ('samples.png', 'color_distributions.png', 'image_sizes.png'):
        display(Image(filename=str(OUTPUT_DIR / 'eda' / name)))
    """)

    markdown(r"""
    ## 2. Preprocesamiento y particiones (5 puntos)

    Cada imagen se convierte a **RGB**, se redimensiona a **64 × 64** y se transforma
    a un tensor `C × H × W`. La normalización utilizada es
    \(x_{norm} = 2x/255 - 1\), compatible con la salida **Tanh** de ambos decodificadores.
    Una salida Sigmoid requeriría usar `[0, 1]`; aquí no se combinan esas convenciones.

    Se utiliza aproximadamente **80 % entrenamiento, 10 % validación y 10 % prueba**.
    Los archivos con el mismo SHA-256 se asignan juntos para evitar que un duplicado
    exacto aparezca en distintas particiones. La proporción puede variar levemente
    por el tamaño de esos grupos. El control no identifica duplicados perceptuales.

    La validación selecciona el mejor checkpoint. El test se utiliza después del
    entrenamiento para la comparación final. Si se limita el número de muestras,
    se conserva la selección reproducible y se informa su tamaño.
    """)
    code("""
    manifest = split_manifest(full_manifest, seed=SETTINGS['seed'], max_samples=MAX_SAMPLES)
    manifest_path = OUTPUT_DIR / 'manifest.csv'

    def partition_signature(frame):
        records = frame[['sha256', 'split']].astype(str).sort_values(['sha256', 'split']).to_csv(index=False)
        return hashlib.sha256(records.encode('utf-8')).hexdigest()

    if manifest_path.exists():
        previous_manifest = pd.read_csv(manifest_path)
        if partition_signature(previous_manifest) != partition_signature(manifest):
            raise ValueError('Esta carpeta contiene otra partición. Selecciona un OUTPUT_DIR nuevo.')
    provenance_path = OUTPUT_DIR / 'data_provenance.json'
    if provenance_path.exists():
        previous_provenance = json.loads(provenance_path.read_text(encoding='utf-8'))
        if previous_provenance.get('sha256') != partition_signature(manifest):
            raise ValueError('La firma de datos no coincide con el experimento guardado. Usa un OUTPUT_DIR nuevo.')
    manifest.to_csv(manifest_path, index=False)
    assert manifest.groupby('sha256')['split'].nunique().max() == 1, 'Fuga de duplicados exactos.'
    datasets = {name: AnimeFaceDataset(manifest.loc[manifest['split'] == name].reset_index(drop=True))
                for name in ('train', 'val', 'test')}
    if any(len(ds) == 0 for ds in datasets.values()):
        raise ValueError('Cada partición debe contener al menos una imagen; aumenta el tamaño de la muestra.')
    sizes = pd.DataFrame({'imágenes': {name: len(ds) for name, ds in datasets.items()}})
    sizes['fracción'] = sizes['imágenes'] / len(manifest)
    display(sizes)
    sample = datasets['train'][0]
    print('Tensor:', tuple(sample.shape), '| rango:', float(sample.min()), float(sample.max()))
    print('Muestra del experimento:', len(manifest), 'de', len(full_manifest), 'imágenes válidas.')
    print('Firma de la partición:', partition_signature(manifest))
    """)

    markdown(r"""
    ## 3. Fundamentación y arquitectura (20 puntos)

    ### Autoencoder convolucional

    Un codificador \(z=f_\theta(x)\) comprime la imagen y un decodificador
    \(\hat{x}=g_\phi(z)\) intenta reconstruirla. El objetivo es minimizar el error
    cuadrático medio entre entrada y reconstrucción. La representación compacta
    obliga al modelo a conservar información útil. Los autoencoders son anteriores
    a este proyecto; [Hinton y Salakhutdinov (2006)](https://doi.org/10.1126/science.1127647)
    presentan un antecedente relevante de reducción de dimensionalidad con redes profundas.
    Aquí se utiliza una implementación convolucional entrenada directamente con Adam,
    sin reproducir el procedimiento de preentrenamiento de ese artículo.

    ### Variational Autoencoder

    El VAE de [Kingma y Welling](https://arxiv.org/abs/1312.6114) aprende una distribución
    aproximada \(q_\theta(z|x)=\mathcal{N}(\mu,\mathrm{diag}(\sigma^2))\).
    Durante entrenamiento usa la reparametrización
    \(z=\mu+\exp(0.5\log\sigma^2)\odot\epsilon\), con \(\epsilon\sim\mathcal{N}(0,I)\).
    Esto permite propagar gradientes a través del muestreo. La regularización aproxima
    los códigos al prior normal y facilita generar muestras con \(z\sim\mathcal{N}(0,I)\).

    La pérdida implementada es una versión ponderada de reconstrucción más divergencia KL:

    \[
    \mathcal{L}_{VAE}=\operatorname{MSE}(x,\hat{x})+\beta_t\,
    \frac1B\sum_{i=1}^{B}\left[-\frac12\sum_{j=1}^{d_z}
    \left(1+\log\sigma^2_{ij}-\mu_{ij}^2-\exp(\log\sigma^2_{ij})\right)\right].
    \]

    La MSE promedia imágenes, canales y píxeles; la KL suma las dimensiones latentes
    y promedia el batch. Por tanto, la escala de `beta` depende de estas reducciones.
    El calentamiento incrementa su peso hasta el valor configurado. No se comparan
    directamente las pérdidas totales de AE y VAE; se compara su MSE sobre iguales imágenes.

    ### Diseño estructural común

    | Etapa | Tipo de capa | Tamaño espacial |
    | --- | --- | --- |
    | Entrada | Tensor RGB | 3 × 64 × 64 |
    | Codificador | 4 bloques Conv2d, normalización y activación | 64 → 32 → 16 → 8 → 4 |
    | Cuello de botella AE | Flatten + Linear | Vector de dimensión `latent_dim` |
    | Cuello de botella VAE | Flatten + dos Linear | Media y logvarianza de dimensión `latent_dim` |
    | Decodificador | Linear, reshape y bloques de expansión convolucional | 4 → 8 → 16 → 32 → 64 |
    | Salida | 3 canales y Tanh | 3 × 64 × 64 en [-1, 1] |

    Son redes **CNN con capas lineales**, sin RNN. La inspección siguiente muestra
    las capas, activaciones y parámetros exactos de la configuración ejecutada.
    Ambos modelos usan Adam, igual tasa de aprendizaje y presupuesto de épocas.
    """)
    code("""
    configs = {kind: TrainConfig(model_type=kind, **SETTINGS) for kind in ('ae', 'vae')}
    architecture_rows = []
    for kind, config in configs.items():
        model = build_model(kind, latent_dim=config.latent_dim, base_channels=config.base_channels)
        print(kind.upper(), '\\n', model, '\\n')
        architecture_rows.append({'modelo': kind.upper(),
                                  'parámetros entrenables': sum(p.numel() for p in model.parameters() if p.requires_grad),
                                  'dimensión latente': model.latent_dim})
    display(pd.DataFrame(architecture_rows))
    display(pd.DataFrame({kind.upper(): asdict(config) for kind, config in configs.items()}))
    """)

    markdown("""
    ## 4. Implementación en PyTorch (30 puntos)

    `dreamanime/models.py` implementa el codificador, decodificador y reparametrización;
    `dreamanime/training.py` implementa el ciclo de batches, optimización y validación.
    El entrenamiento comprueba que las pérdidas sean finitas, guarda estados completos
    y conserva el checkpoint de menor MSE de validación. La inferencia del VAE usa `mu`
    cuando se quiere una reconstrucción determinista; la generación usa un vector normal.

    Las siguientes líneas verifican los contratos de entrada y salida antes de entrenar.
    """)
    code("""
    for implementation in (Autoencoder, VariationalAutoencoder, loss_components):
        display(Markdown('### Código: ' + implementation.__name__ + '\\n\\n```python\\n'
                         + inspect.getsource(implementation) + '\\n```'))

    example_batch = torch.stack([datasets['train'][i] for i in range(min(2, len(datasets['train'])))])
    for kind, config in configs.items():
        probe = build_model(kind, latent_dim=config.latent_dim, base_channels=config.base_channels).eval()
        with torch.no_grad():
            result = probe(example_batch)
        reconstructed = result[0] if isinstance(result, tuple) else result
        assert reconstructed.shape == example_batch.shape
        assert torch.isfinite(reconstructed).all()
        assert reconstructed.min() >= -1 and reconstructed.max() <= 1
        print(kind.upper(), ':', tuple(example_batch.shape), '->', tuple(reconstructed.shape))
    del probe
    """)

    markdown("""
    ## 5. Entrenamiento, entorno y checkpoints (20 puntos)

    Cada experimento guarda configuración, dispositivo, memoria disponible cuando se
    puede consultar, tiempo total, tiempo e iteraciones por época y curvas en CSV/JSON.
    `best.pt` corresponde a la menor MSE de validación y `last.pt` al estado final;
    también se guardan checkpoints y mosaicos periódicos. La prueba no participa en
    la selección de estos pesos. Se vuelve a entrenar cuando faltan checkpoints o
    cuando se establece `DREAMANIME_RUN_TRAINING=1` en una carpeta nueva. Una carpeta
    que ya contiene checkpoints se protege para conservar su evidencia.

    Al reutilizar un experimento se verifican los parámetros que afectan a su resultado
    y la partición guardada. Las filas impresas a continuación documentan lo realmente ejecutado.
    """)
    code("""
    runs = {kind: OUTPUT_DIR / kind for kind in ('ae', 'vae')}
    results = {}
    checkpoint_metadata = {}
    configuration_keys = ('model_type', 'epochs', 'batch_size', 'learning_rate', 'latent_dim',
                          'base_channels', 'beta', 'kl_warmup_epochs', 'seed')
    will_train = any(not (path / 'best.pt').exists() for path in runs.values())
    if will_train:
        # Verificar también los modelos ya presentes antes de escribir metadatos o entrenar el que falta.
        for kind, run_dir in runs.items():
            if (run_dir / 'best.pt').is_file():
                existing_model, existing_checkpoint = load_model(run_dir / 'best.pt', device='cpu')
                requested = asdict(configs[kind])
                different = {key: (existing_checkpoint['config'].get(key), requested[key])
                             for key in configuration_keys
                             if existing_checkpoint['config'].get(key) != requested[key]}
                del existing_model
                if different:
                    raise ValueError(f'Configuración diferente para {kind}: {different}. Usa otro OUTPUT_DIR.')
        for run_dir in runs.values():
            if not (run_dir / 'best.pt').exists() and any(run_dir.glob('*.pt')):
                raise FileExistsError('Hay checkpoints incompletos en esta carpeta. Usa un OUTPUT_DIR nuevo.')
        experiment = {**SETTINGS, 'max_samples': MAX_SAMPLES or 0, 'split_seed': SETTINGS['seed'],
                      'data_dir': str(DATA_DIR), 'n_images': len(manifest), 'models': list(runs),
                      'threads': torch.get_num_threads()}
        provenance = {'sha256': partition_signature(manifest), 'total_available': len(full_manifest),
                      'used': len(manifest), 'counts': manifest['split'].value_counts().to_dict(),
                      'seed': SETTINGS['seed'], 'max_samples': MAX_SAMPLES or 0, 'exact_duplicates_grouped': True}
        (OUTPUT_DIR / 'experiment.json').write_text(json.dumps(experiment, indent=2), encoding='utf-8')
        provenance_path.write_text(json.dumps(provenance, indent=2), encoding='utf-8')
    for kind, run_dir in runs.items():
        checkpoint_path = run_dir / 'best.pt'
        if checkpoint_path.exists() and not RUN_TRAINING:
            loaded_model, checkpoint = load_model(checkpoint_path, device='cpu')
            saved_config = checkpoint.get('config', {})
            requested_config = asdict(configs[kind])
            mismatches = {key: (saved_config.get(key), requested_config[key])
                          for key in configuration_keys
                          if saved_config.get(key) != requested_config[key]}
            if mismatches:
                raise ValueError(f'Configuración diferente para {kind}: {mismatches}. Usa otro OUTPUT_DIR o ajusta la configuración.')
            summary_file = run_dir / 'summary.json'
            results[kind] = json.loads(summary_file.read_text(encoding='utf-8')) if summary_file.exists() else {'checkpoint': str(checkpoint_path)}
            print(kind.upper(), ': checkpoint existente verificado.')
            checkpoint_metadata[kind] = {'epoch': checkpoint['epoch'],
                                         'parameters': sum(p.numel() for p in loaded_model.parameters())}
            del loaded_model
        else:
            results[kind] = train_model(datasets['train'], datasets['val'], run_dir, configs[kind])
            loaded_model, checkpoint = load_model(checkpoint_path, device='cpu')
            checkpoint_metadata[kind] = {'epoch': checkpoint['epoch'],
                                         'parameters': sum(p.numel() for p in loaded_model.parameters())}
            del loaded_model
        environment_file = run_dir / 'environment.json'
        if environment_file.exists():
            display(Markdown('**Entorno de ' + kind.upper() + '**'))
            display(pd.Series(json.loads(environment_file.read_text(encoding='utf-8')), name='Valor').to_frame())
        summary = {key: value for key, value in results[kind].items()
                   if key not in ('history', 'environment', 'config')}
        display(pd.Series(summary, name=kind.upper()).to_frame())
        history = pd.read_csv(run_dir / 'history.csv')
        display(history)
    """)

    markdown("""
    ## 6. Evaluación (10 puntos)

    Se evalúan los pesos seleccionados mediante validación sobre las imágenes reservadas
    de test. MSE y MAE menores indican mejor reconstrucción píxel a píxel; PSNR mayor
    indica menor error relativo al rango `[0, 1]`. No son medidas suficientes del realismo
    de una muestra generada. Las curvas permiten observar progreso, brecha de generalización
    y oscilaciones. En el VAE se inspecciona también la KL: una KL muy pequeña acompañada
    de códigos poco informativos puede sugerir colapso del posterior, aunque no lo demuestra
    por sí sola.

    La aleatoriedad del VAE durante entrenamiento introduce una diferencia respecto a
    la reconstrucción determinista de validación; por eso sus curvas no son idénticas
    incluso en ausencia de sobreajuste. La MSE de entrenamiento se mide en `[-1, 1]`,
    mientras que las métricas de esta tabla utilizan `[0, 1]`.
    """)
    code("""
    evaluation_dir = OUTPUT_DIR / 'evaluation'
    comparison_path = evaluation_dir / 'comparison.json'
    cache_is_compatible = False
    if comparison_path.is_file():
        cached_comparison = pd.DataFrame(json.loads(comparison_path.read_text(encoding='utf-8')))
        required = {'model', 'best_epoch', 'parameters', 'n_images', 'mse', 'mae', 'psnr_mean_db'}
        figures_exist = all((evaluation_dir / name).is_file() for name in
                            ('learning_curves.png', 'ae_reconstructions.png', 'vae_reconstructions.png'))
        if required.issubset(cached_comparison.columns) and len(cached_comparison) == 2 and figures_exist:
            rows = {str(row['model']).lower(): row for row in cached_comparison.to_dict('records')}
            cache_is_compatible = set(rows) == set(runs) and all(
                rows[kind]['n_images'] == len(datasets['test'])
                and rows[kind]['best_epoch'] == checkpoint_metadata[kind]['epoch']
                and rows[kind]['parameters'] == checkpoint_metadata[kind]['parameters']
                and comparison_path.stat().st_mtime >= max((path / 'best.pt').stat().st_mtime,
                                                           (path / 'history.csv').stat().st_mtime)
                for kind, path in runs.items())
    if cache_is_compatible:
        comparison = cached_comparison
        print('Evaluación guardada compatible: se reutilizan las métricas y figuras del test.')
    else:
        comparison = compare_runs(list(runs.values()), datasets['test'], evaluation_dir,
                                  batch_size=SETTINGS['batch_size'], device=DEVICE)
    display(comparison)
    for path in sorted(evaluation_dir.glob('*.png')):
        display(Image(filename=str(path)))
    trained_models = {}
    for kind, run_dir in runs.items():
        model, _ = load_model(run_dir / 'best.pt', device=DEVICE)
        trained_models[kind] = model
    """)
    code("""
    # Ejemplos guardados durante entrenamiento: primera, intermedia y última imagen disponible.
    for kind, run_dir in runs.items():
        images = sorted(run_dir.rglob('*.png'))
        if images:
            indices = sorted(set([0, len(images) // 2, len(images) - 1]))
            display(Markdown('**Evolución visual guardada: ' + kind.upper() + '**'))
            for index in indices:
                print(images[index].relative_to(run_dir))
                display(Image(filename=str(images[index])))
    """)

    markdown(r"""
    ### Espacio latente del VAE

    Se generan rostros con \(z\sim\mathcal{N}(0,I)\), se interpola entre los códigos
    de dos imágenes y se cambia una coordenada manteniendo las demás constantes.
    El recorrido permite observar si las transiciones afectan color, contorno o detalles.
    Las coordenadas no poseen de antemano un significado como «sonrisa» o «color de pelo»;
    interpretarlas exige observar los cambios obtenidos.

    La proyección PCA de los códigos resume su variación en dos dimensiones, sin etiquetas
    semánticas. Una nube extendida no demuestra diversidad perceptual de los rostros.
    Las estadísticas de variación de píxeles son diagnósticos y no equivalen a FID,
    cobertura de modos o una medida de calidad perceptual.
    """)
    code("""
    latent_dir = OUTPUT_DIR / 'latent'
    if len(datasets['test']) < 2:
        display(Markdown('El test contiene una sola imagen; el análisis latente comparativo requiere al menos dos. Aumenta la muestra en un experimento nuevo.'))
    else:
        latent_results = plot_latent_analysis(trained_models['vae'], datasets['test'], latent_dir, device=DEVICE)
        display(pd.Series(latent_results, name='Resultado').to_frame())
        for path in sorted(latent_dir.glob('*.png')):
            display(Markdown('**' + path.stem.replace('_', ' ') + '**'))
            display(Image(filename=str(path)))
    """)

    markdown("""
    ## 7. Análisis de resultados y demostración externa (5 puntos)

    Para una entrada completamente ajena al dataset se utiliza `assets/external_face.png`,
    una ilustración sencilla creada para este proyecto. No se emplea en entrenamiento,
    validación ni selección del checkpoint. La demostración comprueba el flujo completo
    de reconstrucción y muestra cómo se comportan los modelos ante un cambio de dominio.
    Por tratarse de un boceto, su error no representa el rendimiento sobre otra colección
    de rostros de anime. También puede reemplazarse por una imagen propia.
    """)
    code("""
    external_image = ROOT / 'assets' / 'external_face.png'
    if not external_image.is_file():
        raise FileNotFoundError('Falta assets/external_face.png para la demostración fuera del dataset.')
    external_result = external_demo([path / 'best.pt' for path in runs.values()], external_image,
                                    OUTPUT_DIR / 'external', device=DEVICE)
    for path in sorted((OUTPUT_DIR / 'external').glob('*.png')):
        display(Image(filename=str(path)))
    for path in sorted((OUTPUT_DIR / 'external').glob('*.json')):
        display(pd.DataFrame(json.loads(path.read_text(encoding='utf-8'))) if isinstance(json.loads(path.read_text(encoding='utf-8')), list)
                else json.loads(path.read_text(encoding='utf-8')))
    """)
    code("""
    # Conclusiones numéricas derivadas de esta ejecución, sin atribuir calidad no medida.
    table = comparison.copy()
    best_row = table.loc[table['mse'].idxmin()]
    model_column = next((name for name in ('model_type', 'model', 'modelo') if name in table.columns), None)
    best_name = str(best_row[model_column]).upper() if model_column else str(best_row.name)
    conclusion = (
        f'### Lectura del experimento ejecutado\\n\\n'
        f'Se utilizaron **{len(manifest):,} imágenes** de **{len(full_manifest):,} válidas**, '
        f'con **{SETTINGS["epochs"]} épocas por modelo**, dimensión latente '
        f'**{SETTINGS["latent_dim"]}** y **{SETTINGS["base_channels"]} canales base. '
        f'El menor MSE de reconstrucción de test corresponde a **{best_name}** '
        f'(**{best_row["mse"]:.6f}**, rango de píxeles [0, 1]). '
        'Esta comparación mide reconstrucción, no establece un ganador en realismo generativo.\\n\\n'
    )
    if len(manifest) < len(full_manifest) or SETTINGS['epochs'] < 30:
        conclusion += ('**Alcance limitado:** esta ejecución utiliza una muestra y/o un presupuesto reducido. '
                       'Sirve como experimento inicial; no permite concluir que los modelos hayan convergido '
                       'sobre todo el dataset.\\n\\n')
    display(Markdown(conclusion))

    stability = []
    for kind, run_dir in runs.items():
        history = pd.read_csv(run_dir / 'history.csv')
        validation_column = next((c for c in ('val_mse', 'validation_mse', 'val_reconstruction') if c in history), None)
        if validation_column:
            values = history[validation_column].astype(float)
            stability.append({'modelo': kind.upper(), 'MSE val inicial': values.iloc[0],
                              'MSE val final': values.iloc[-1], 'MSE val mínima': values.min(),
                              'épocas con aumento MSE val': int((values.diff() > 0).sum()),
                              'épocas registradas': len(values)})
    display(pd.DataFrame(stability))
    qualitative_path = OUTPUT_DIR / 'qualitative.md'
    if qualitative_path.is_file():
        display(Markdown(qualitative_path.read_text(encoding='utf-8')))
        print('Fuente de observaciones visuales:', qualitative_path)
    """)
    markdown("""
    ### Interpretación y límites

    - **Reconstrucción:** contrastar los originales y sus reconstrucciones. Un MSE reducido
      puede coexistir con bordes borrosos: promediar detalles disminuye la pérdida sin
      preservar necesariamente la nitidez percibida. El AE optimiza este objetivo de forma directa.
    - **Generación:** observar las muestras del prior del VAE. El modelo cumple su propósito
      generativo solo en la medida en que aparecen rostros coherentes y variados; el hecho de
      producir una imagen no basta. La regularización puede sacrificar precisión de reconstrucción.
    - **Estabilidad:** las épocas con aumento de pérdida no equivalen por sí mismas a divergencia.
      Una tendencia sostenida, pérdidas no finitas o salidas repetitivas justifican investigar
      la tasa de aprendizaje, el peso KL o la capacidad. Con pocas épocas no se demuestra convergencia.
    - **Espacio latente:** revisar las interpolaciones y los recorridos para describir qué
      rasgos cambian efectivamente. No se asigna significado semántico fijo a cada coordenada.
    - **Generalización:** la demostración externa evidencia respuesta ante una entrada nueva;
      una sola imagen no permite estimar rendimiento externo. Tampoco se realizó una auditoría
      de memorización ni una separación por identidad de personaje.

    Una comparación más concluyente requiere repetir con varias semillas, mantener un
    presupuesto comparable, documentar la variabilidad y efectuar una revisión visual
    de las muestras sin usar el test para ajustar hiperparámetros. La ausencia de una GAN
    responde a la elección de las dos arquitecturas mínimas requeridas: AE y VAE.

    ## Referencias

    1. Hinton, G. E. y Salakhutdinov, R. R. (2006). *Reducing the Dimensionality of Data with Neural Networks*.
       Science, 313(5786), 504–507. [DOI](https://doi.org/10.1126/science.1127647).
    2. Kingma, D. P. y Welling, M. (2013/2014). *Auto-Encoding Variational Bayes*.
       [arXiv:1312.6114](https://arxiv.org/abs/1312.6114).
    3. splcher. *Anime Face Dataset*. [Kaggle](https://www.kaggle.com/datasets/splcher/animefacedataset).
    """)

    for index, cell in enumerate(cells):
        cell['id'] = f'dreamanime-{index:02d}'
    return {"cells": cells, "metadata": {
        "kernelspec": {"display_name": "Python (DreamAnime)", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.12"},
    }, "nbformat": 4, "nbformat_minor": 5}


if __name__ == '__main__':
    root = Path(__file__).resolve().parents[1]
    destination = root / 'notebooks' / 'DreamAnime.ipynb'
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(build_notebook(), ensure_ascii=False, indent=1) + '\n', encoding='utf-8')
    print(destination)
