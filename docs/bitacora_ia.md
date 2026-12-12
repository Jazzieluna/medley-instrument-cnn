# Bitacora de Uso de Herramientas de Inteligencia Artificial

**Proyecto:** Reconocimiento de Instrumentos Musicales en Grabaciones Solistas (`medley-instrument-cnn`)  
**Autores:** Jassiel Luna Cantu y André Michel Marín Espinoza  
**Herramienta de IA utilizada:** Gemini (Google)  
**Periodo:** Diciembre de 2026  

---

## 1. Declaracion general de uso

Durante el desarrollo de este proyecto, el uso de inteligencia artificial generativa se limitó estrictamente a tres áreas específicas:

1. **Apoyo en el estado del arte:** orientación inicial para identificar literatura relevante sobre reconocimiento de instrumentos musicales, espectrogramas log-mel, redes convolucionales en audio y técnicas de aumento de datos (SpecAugment).
2. **Escritura del reporte y documentación:** apoyo en la estructuración, redacción y formato del artículo científico y de la documentación del repositorio (`README.md` y esta bitácora).
3. **Implementación de código bajo especificación directa:** en el apartado de programación, los autores definieron la arquitectura, el flujo experimental, los parámetros y los requisitos exactos de cada módulo; posteriormente, se le indicó específicamente al asistente qué debía programar para generar el código correspondiente.

Todas las decisiones metodológicas, la ejecución de los experimentos en entorno local y en Google Colab, la recolección de métricas, la validación de resultados, las pruebas de la aplicación y la verificación de fuentes originales fueron realizadas directamente por los autores. Ningún resultado, métrica o gráfica fue generado ni alterado mediante IA.

---

## 2. Registro detallado por area de uso

| Area de uso | Intervencion de la IA | Direccion y verificacion de los autores |
| --- | --- | --- |
| **Estado del arte** | Sugerencia inicial de artículos y referencias clave relacionadas con Medley-solos-DB, clasificación de instrumentos con CNNs, comparativas MFCC vs. Log-Mel y SpecAugment. | Selección de fuentes pertinentes, búsqueda en repositorios originales (IEEE, ISMIR, Interspeech, Zenodo) y verificación directa de cada referencia antes de incluirla en el trabajo. |
| **Programacion del proyecto** | Escritura del código de los scripts y módulos solicitados (`preprocess.py`, ajustes en `Entrenamiento_CNN_Medley.ipynb`, `app.py` en Gradio y utilidades de extracción de errores) siguiendo las especificaciones puntuales indicadas por los autores. | Definición del diseño técnico y experimental (particiones sin fuga de `song_id`, parámetros de audio, arquitectura CNN, protocolo de validación/prueba y diseño de la demo), revisión del código generado, ejecución completa en local y Colab, y comprobación de su correcto funcionamiento. |
| **Escritura del reporte y documentacion** | Apoyo en la redacción, organización de secciones y formato en LaTeX (LNCS) y Markdown (`README.md`, bitácora). | Integración de los resultados reales obtenidos (`F1 macro` en prueba: `0.570` línea base, `0.666 ± 0.060` CNN sin aumento y `0.688 ± 0.026` CNN + SpecAugment), redacción del análisis crítico, interpretación de errores y revisión final del contenido. |

---

## 3. Verificacion de integridad

* **Autenticidad de resultados:** Todas las cifras y figuras reportadas provienen de la ejecución directa del código por parte de los autores y pueden regenerarse a partir de los archivos en `results/` mediante `python scripts/make_results_table.py`.
* **Rigor metodológico:** Se respetó la separación estricta entre validación y prueba, manteniendo la variante elegida en validación (`CNN sin aumento`) sin reajustes posteriores tras evaluar en el conjunto de prueba.
* **Verificación bibliográfica:** Todas las citas sugeridas para el estado del arte fueron contrastadas en sus publicaciones originales por los autores.
