# Declaracion de Contribuciones

**Proyecto:** Reconocimiento de Instrumentos Musicales en Grabaciones Solistas (`medley-instrument-cnn`)  
**Autores:** Jassiel Luna Cantu y André Michel Marín Espinoza  
**Periodo:** Diciembre de 2026  

---

## 1. Resumen de responsabilidades

| Componente / Tarea | Responsable |
| --- | --- |
| Configuracion del entorno y repositorio (Conda, Git/GitHub) | Jassiel Luna Cantu |
| Descarga y limpieza del conjunto de datos (Medley-solos-DB v1.2) | André Michel Marín Espinoza |
| Preprocesamiento, verificacion de fuga (`song_id`) y extraccion de rasgos | Jassiel Luna Cantu |
| Implementacion y evaluacion de la linea base (MFCC + Regresion Logistica) | Jassiel Luna Cantu |
| Entrenamiento de la CNN, estudio de ablacion (SpecAugment) y evaluacion final | Jassiel Luna Cantu |
| Consolidacion de resultados y scripts de reproducibilidad (`make_results_table.py`) | Jassiel Luna Cantu |
| Analisis cualitativo y revision auditiva de errores (`pick_clips.py`) | André Michel Marín Espinoza |
| Desarrollo y pruebas de la demo interactiva en Gradio (`app.py`) | Jassiel Luna Cantu |
| Revision de literatura, estado del arte y verificacion de referencias | André Michel Marín Espinoza |
| Redaccion y maquetacion del articulo cientifico en LaTeX (LNCS) | André Michel Marín Espinoza |
| Diapositivas en PDF y documentacion del repositorio (`README.md`, bitacora) | André Michel Marín Espinoza |

---

## 2. Desglose detallado por autor

### Jassiel Luna Cantu
* **Infraestructura y control de versiones:** Configuración del entorno de desarrollo en Conda (`medley-cnn`), definición de la estructura del repositorio, archivo `.gitignore`, `requirements.txt` y gestión de ramas y versiones en GitHub.
* **Preprocesamiento y verificacion de datos:** Implementación y ejecución de `scripts/preprocess.py` para comprobar la ausencia de fuga de canciones (`song_id`) entre particiones, extracción paralela de espectrogramas log-mel y coeficientes MFCC, normalización con estadísticas de entrenamiento y generación de `class_distribution.png`.
* **Modelado y experimentacion:** Desarrollo y evaluación de la línea base (`src/train_baseline.py`), así como el entrenamiento completo de la CNN en Google Colab (GPU Tesla T4) mediante `notebooks/Entrenamiento_CNN_Medley.ipynb`, incluyendo el estudio de ablación con SpecAugment en 3 semillas, selección en validación y evaluación única en prueba.
* **Reproducibilidad y aplicacion interactiva:** Organización de artefactos finales en `models/` y `results/`, automatización de tablas reproducibles (`scripts/make_results_table.py`), y programación y pruebas locales de la demo en Gradio (`app.py`) con promediado por ventanas deslizantes.

### André Michel Marín Espinoza
* **Adquisicion y preparacion inicial de datos:** Descarga completa de Medley-solos-DB (v1.2) desde Zenodo, descompresión del archivo original y depuración de archivos ocultos de metadatos (`._*.wav`).
* **Analisis cualitativo de errores:** Selección de muestras mal clasificados del conjunto de prueba mediante `scripts/pick_clips.py`, inspección auditiva de los clips y diagnóstico de los patrones principales de confusión entre instrumentos.
* **Estado del arte y redaccion cientifica:** Búsqueda, lectura y verificación directa de las referencias bibliográficas en sus fuentes originales, así como la redacción, estructuración y maquetación del artículo científico en formato LaTeX (LNCS).
* **Documentacion y presentacion:** Elaboración de las diapositivas en PDF para la exposición y redacción de la documentación general del repositorio (`README.md` y `docs/bitacora_ia.md`).

---

## 3. Conformidad

Ambos autores confirman que el desglose anterior refleja de manera fiel y transparente su participación en el proyecto y asumen responsabilidad conjunta sobre la integridad académica de los entregables.
