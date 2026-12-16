# Auditoría por fases de sintonización y horizonte

Se analizaron los 152 episodios guardados de `rail-independent-tuning-v1` sin nuevas simulaciones: 32 de desarrollo y 120 independientes. El análisis crea seis ventanas por episodio y 360 comparaciones emparejadas. La trayectoria es `combined`; las semillas independientes 17001–17010 son las mismas en cada variante. Los ajustes seleccionados (`both`, horizonte 2 s) se eligieron para cada predictor en la rejilla de desarrollo sobre dos semillas y ambas plantas. La misma opción ganó para ambos. Las comparaciones no demuestran una sintonización óptima.

El error de referencia vertical se reconstruyó de las transiciones guardadas y se comprobó, episodio a episodio, que su pico global coincide con el registrado en los metadatos. El informe muestra las diferencias emparejadas `calibrated − zero`; signo positivo indica que zero tuvo un pico menor. Los valores son medias de diez diferencias en milímetros.

| Planta | Ajuste | Descenso 24–40 s | Maniobra 24–56 s | Desde 24 s hasta final |
|---|---|---:|---:|---:|
| Nominal | Pesos compartidos, 2 s | +2.110 | +2.110 | +0.756 |
| Nominal | Pesos seleccionados, 2 s | +0.090 | +0.090 | +2.233 |
| Nominal | Pesos compartidos, 2.4 s | +0.135 | +0.135 | -0.190 |
| Servo degradado | Pesos compartidos, 2 s | +2.993 | +2.993 | +2.957 |
| Servo degradado | Pesos seleccionados, 2 s | -0.043 | -0.043 | +1.946 |
| Servo degradado | Pesos compartidos, 2.4 s | +0.053 | +0.053 | -0.326 |

La brecha se reduce durante la maniobra para los pesos seleccionados y el horizonte más largo. Con los pesos seleccionados y el servo degradado, calibrated tiene un pico de descenso menor en 7/10 pares, con una diferencia media pequeña (-0.043 mm). Estas cifras no demuestran equivalencia ni superioridad general. En la ventana 24–64 s el resultado cambia: con pesos seleccionados zero tiene menor pico en los 20 pares; con horizonte de 2.4 s, calibrated tiene menor pico en los 20. Para ambos ajustes, en cada una de esas 40 variantes por ajuste, el pico de 24–64 supera el de 24–56, por lo que el máximo se da después de 56 s. La ventana posterior incluye la fase de parada, pero atribuirle una causa dinámica requiere inspección adicional.

## Actividad de actuadores entre 24 y 56 s

Medias de diez semillas por planta, para cada predictor. La variación de motor es la suma de incrementos absolutos de los dos mandos normalizados aplicados dentro de la ventana. La fuerza del carro es la señal simulada `rail_effort_n`, en newtons. Ninguna es una medida de energía o consumo real.

| Planta | Configuración | Predictor | Pico vertical (cm) | RMSE vertical (cm) | Variación motores | Fuerza media absoluta carro (N) | Pico fuerza carro (N) |
|---|---|---|---:|---:|---:|---:|---:|
| Nominal | Compartidos 2 s | zero | 3.357 | 1.615 | 124.35 | 0.609 | 1.137 |
| Nominal | Compartidos 2 s | calibrated | 3.568 | 1.779 | 123.97 | 0.616 | 1.138 |
| Nominal | Seleccionados 2 s | zero | 2.194 | 0.888 | 142.34 | 0.587 | 1.158 |
| Nominal | Seleccionados 2 s | calibrated | 2.203 | 0.890 | 142.20 | 0.587 | 1.158 |
| Nominal | Compartidos 2.4 s | zero | 2.838 | 1.183 | 145.97 | 0.589 | 1.135 |
| Nominal | Compartidos 2.4 s | calibrated | 2.851 | 1.192 | 145.82 | 0.589 | 1.135 |
| Degradada | Compartidos 2 s | zero | 3.537 | 1.765 | 124.40 | 0.619 | 1.135 |
| Degradada | Compartidos 2 s | calibrated | 3.837 | 1.981 | 123.88 | 0.628 | 1.136 |
| Degradada | Seleccionados 2 s | zero | 2.403 | 1.033 | 142.59 | 0.591 | 1.154 |
| Degradada | Seleccionados 2 s | calibrated | 2.398 | 1.026 | 142.34 | 0.590 | 1.154 |
| Degradada | Compartidos 2.4 s | zero | 3.042 | 1.323 | 146.05 | 0.594 | 1.134 |
| Degradada | Compartidos 2.4 s | calibrated | 3.048 | 1.326 | 145.81 | 0.594 | 1.135 |

En estas ventanas, la mayor variación de motor acompaña a los ajustes seleccionados y al horizonte más largo. No prueba mayor potencia ni explica por sí sola el cambio de error. Ninguna de las seis ventanas evaluadas en los 152 episodios alcanzó el umbral de saturación de motor `|mando| ≥ 0.999` ni el umbral de fuerza del carro `|fuerza| ≥ 0.999 × límite`. El máximo de `rail_effort_n` observado entre esas ventanas fue 1.183 N. Esto describe solo las señales guardadas y no certifica márgenes del vehículo real.

## Interpretación y trazabilidad

Los resultados apoyan un estudio acotado sobre cómo cambian las comparaciones con el horizonte, los pesos y la ventana de evaluación. No identifican una causa física única. La ausencia de salidas laterales fuera de ±5 cm en el otro ensayo tampoco demuestra control horizontal perfecto o margen ilimitado. La reducción de brecha bajo pesos ajustados no permite afirmar que identificar el actuador no aporte valor en general.

Tablas reproducibles: `outputs/rail-independent-tuning-v1/audit-phase-v1/phase_trials.csv`, `paired_phases.csv` y `paired_summary.csv`. La figura `paired_phase_windows.pdf` es diagnóstica. El script comprueba los 152 archivos y el error global previo. Un nuevo análisis debe utilizar una carpeta de salida nueva para preservar los resultados existentes.
