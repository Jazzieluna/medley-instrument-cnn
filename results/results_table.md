| Modelo | F1 macro val. | Exactitud val. | F1 macro prueba | Exactitud prueba |
| --- | --- | --- | --- | --- |
| Línea base (MFCC + reg. logística) | 0.674 | 0.772 | 0.570 | 0.655 |
| CNN sin aumento * | 0.798 ± 0.021 | 0.895 ± 0.005 | 0.666 ± 0.060 | 0.728 ± 0.071 |
| CNN + SpecAugment | 0.789 ± 0.003 | 0.888 ± 0.010 | 0.688 ± 0.026 | 0.795 ± 0.029 |

* Variante elegida con validación. Diferencia de F1 macro en prueba contra la línea base: +9.6 puntos. CNN: media ± desviación estándar de las semillas.
