# Reconocimiento de Instrumentos Musicales en Grabaciones Solistas (Medley-solos-DB)

Proyecto de clasificación de instrumentos musicales en grabaciones solistas mediante una red neuronal convolucional 2D ligera (241,992 parámetros) entrenada sobre espectrogramas log-mel, comparada contra una línea base clásica de regresión logística sobre coeficientes cepstrales en escala Mel (MFCC).

El experimento sigue la partición oficial entre colecciones de **Medley-solos-DB (v1.2)** —sin fuga de canciones (`song_id`) entre entrenamiento, validación y prueba—, evalúa el efecto de **SpecAugment** como estudio de ablación con tres semillas aleatorias por variante e incluye una aplicación interactiva en Gradio para inferencia sobre audios arbitrarios.

## Estructura del repositorio

```text
medley-instrument-cnn/
├── app.py                                 # Demo interactiva en Gradio (inferencia por ventanas de ~3 s)
├── requirements.txt                       # Dependencias de Python
├── docs/
│   ├── bitacora_ia.md                     # Bitacora de uso de herramientas de IA
│   └── contribuciones.md                  # Declaracion de contribuciones
├── models/
│   ├── cnn_final.pt                       # Pesos del modelo final seleccionado en validacion
│   ├── mel_norm_stats.npz                 # Media y desviacion estandar log-mel (calculadas en training)
│   └── classes.csv                        # Mapeo de indices a nombres de instrumentos
├── notebooks/
│   └── Entrenamiento_CNN_Medley.ipynb     # Entrenamiento en GPU (Colab T4), ablacion y prueba de la CNN
├── results/
│   ├── baseline_results.json              # Metricas de validacion y prueba de la linea base
│   ├── baseline_test_report.txt           # Reporte por clase de la linea base en prueba
│   ├── val_runs.csv                       # Resultados por semilla de la CNN en validacion
│   ├── test_runs.csv                      # Resultados por semilla de la CNN en prueba
│   ├── cnn_test_report.txt                # Reporte por clase de la CNN final en prueba
│   ├── cnn_test_errors.csv                # Indice de clips mal clasificados en prueba
│   ├── results_table.md                   # Tabla comparativa principal (Markdown)
│   ├── results_table.tex                  # Tabla comparativa principal (LaTeX)
│   └── figures/                           # Graficas en escala de grises para el articulo LNCS
├── scripts/
│   ├── download_data.py                   # Descarga de Medley-solos-DB v1.2 desde Zenodo
│   ├── preprocess.py                      # Verificacion de fuga y extraccion de log-mel y MFCC
│   ├── make_results_table.py              # Regeneracion automatica de la tabla principal
│   └── pick_clips.py                      # Seleccion de clips mal clasificados para analisis auditivo
└── src/
    └── train_baseline.py                  # Entrenamiento y evaluacion de la linea base (MFCC + RL)
```

*(Las carpetas `data/raw/`, `data/processed/` y `listening/` se excluyen mediante `.gitignore` por el peso de los archivos de audio y tensores preprocesados).*

## Requisitos e instalacion

Probado en **Fedora Linux** con Python 3.11+ (Conda) para preprocesamiento, línea base y demo, y en **Google Colab (GPU Tesla T4)** para el entrenamiento de la CNN.

```bash
git clone [https://github.com/Jazzieluna/medley-instrument-cnn.git](https://github.com/Jazzieluna/medley-instrument-cnn.git)
cd medley-instrument-cnn

conda create -n medley-cnn python=3.11 -y
conda activate medley-cnn
pip install -r requirements.txt
```

## Ejecucion rapida de la demo (sin descargar el dataset)

El repositorio incluye el modelo entrenado (`models/cnn_final.pt`) y las estadísticas de normalización (`models/mel_norm_stats.npz`), por lo que la demo puede ejecutarse inmediatamente tras instalar las dependencias:

```bash
python app.py
```

Abre la dirección local mostrada en consola (`http://127.0.0.1:7860`) para subir un archivo `.wav`/`.mp3` o grabar con micrófono. Para audios mayores a 2.972 s, la aplicación segmenta la señal con 50% de traslape y promedia las probabilidades de todas las ventanas.

## Reproduccion completa de los experimentos

### 1. Descarga del conjunto de datos
Descarga **Medley-solos-DB v1.2** (21,571 clips de 8 instrumentos, ~7.4 GB):

```bash
python scripts/download_data.py
```

Si la conexión con Zenodo se interrumpe, la descarga puede reanudarse con `wget`:

```bash
wget -c --tries=0 --read-timeout=60 -O data/raw/Medley-solos-DB.tar.gz \
  "[https://zenodo.org/records/3464194/files/Medley-solos-DB.tar.gz?download=1](https://zenodo.org/records/3464194/files/Medley-solos-DB.tar.gz?download=1)"
tar -xzf data/raw/Medley-solos-DB.tar.gz -C data/raw/
find data/raw -name "._*.wav" -delete
```

### 2. Preprocesamiento y verificacion de fuga de datos
Verifica que la intersección de `song_id` entre `training` (5,841), `validation` (3,494) y `test` (12,236) sea cero, extrae espectrogramas log-mel (`sr=22050`, `n_fft=1024`, `hop_length=256`, `n_mels=128`) normalizados únicamente con estadísticas de entrenamiento y calcula 20 MFCC (media y desviación estándar):

```bash
python scripts/preprocess.py
```

### 3. Linea base (MFCC + Regresion Logistica)
Selección de `C` usando únicamente validación (métrica principal: F1 macro; `class_weight="balanced"`):

```bash
python src/train_baseline.py
```

Evaluación final única sobre el conjunto de prueba:

```bash
python src/train_baseline.py --test
```

### 4. Entrenamiento de la CNN y estudio de ablacion
Abre `notebooks/Entrenamiento_CNN_Medley.ipynb` en Google Colab con aceleración GPU (T4):

1. Ejecuta el cuaderno con `RUN_TEST = False` para entrenar las 6 corridas (2 variantes: `sin_aug` y `specaugment` × 3 semillas `[0, 1, 2]`) y elegir la variante ganadora en validación.
2. Cambia `RUN_TEST = True` y establece `BASELINE_TEST_F1 = 0.5699` para correr la evaluación única en prueba, generar la matriz de confusión (`confusion_cnn.png`), exportar `cnn_final.pt` y registrar los errores en `cnn_test_errors.csv`.

### 5. Regeneracion de la tabla principal de resultados
Para reconstruir `results/results_table.md` y `results/results_table.tex` directamente a partir de los archivos de salida:

```bash
python scripts/make_results_table.py
```

### 6. Seleccion de clips para analisis cualitativo de errores
Para extraer muestras `.wav` de las confusiones más frecuentes del conjunto de prueba:

```bash
python scripts/pick_clips.py
```

## Resultados principales

| Modelo | F1 macro val. | Exactitud val. | F1 macro prueba | Exactitud prueba |
| --- | --- | --- | --- | --- |
| Línea base (MFCC + reg. logística) | 0.674 | 0.772 | 0.570 | 0.655 |
| CNN sin aumento * | 0.798 ± 0.021 | 0.895 ± 0.005 | 0.666 ± 0.060 | 0.728 ± 0.071 |
| CNN + SpecAugment | 0.789 ± 0.003 | 0.888 ± 0.010 | 0.688 ± 0.026 | 0.795 ± 0.029 |

*\* Variante elegida con validación. Diferencia de F1 macro en prueba contra la línea base: +9.6 puntos. CNN: media ± desviación estándar de las semillas.*

La variante elegida estrictamente con validación (`CNN sin aumento`) alcanzó un F1 macro en prueba de **0.666 ± 0.060**, superando por **+9.6 puntos** a la línea base de MFCC + regresión logística (**0.570**) y confirmando la hipótesis planteada ($\ge 5$ puntos). Por su parte, el estudio de ablación revela que **CNN + SpecAugment** generalizó mejor ante el cambio de colección en prueba (**0.688 ± 0.026** de F1 macro y **0.795 ± 0.029** de exactitud) y redujo a menos de la mitad la desviación estándar entre semillas.

## Documentacion y transparencia

* [Bitácora de uso de IA](docs/bitacora_ia.md)
* [Declaración de contribuciones](docs/contribuciones.md)

## Referencia del conjunto de datos

Lostanlen, V., Cella, C.-E., Bittner, R., & Essid, S. (2019). *Medley-solos-DB: a cross-collection dataset for musical instrument recognition* (Version 1.2). Zenodo. https://zenodo.org/records/3464194

## Autor

**Jassiel Luna Cantu y André Michel Marín Espinoza** — Ingeniería en Inteligencia Artificial, UPIIT-IPN.
