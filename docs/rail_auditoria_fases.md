# Auditoría de corredor y diferencias por fase

Análisis de las trazas guardadas de `rail-nocturna-acotada-v1`: 240 episodios, cuatro trayectorias, tres predictores con pesos compartidos, dos plantas y diez semillas emparejadas. No se han ejecutado nuevas simulaciones.

## Corredor y puertas

Los 240 episodios completaron la duración de la simulación. El criterio conjunto de éxito exige completarla, mantenerse dentro del corredor lateral ±5 cm y vertical ±4 cm desde el inicio, y superar todas las puertas. Dos episodios cumplieron el criterio, por lo que 238 no lo cumplieron.

| Situación | Episodios |
|---|---:|
| Alguna salida del corredor | 237 |
| Alguna puerta fallada | 53 |
| Salida del corredor y puerta fallada | 52 |
| Puerta fallada sin salida del corredor en muestras guardadas | 1 |
| Salida vertical | 237 |
| Salida lateral | 0 |

Todos los fallos de puerta corresponden a `overlap_left`, puerta `turn_1`. Los 53 cruces se detectaron y excedieron la tolerancia vertical de 4 cm, sin exceder la lateral de 5 cm. Los cruces se evalúan mediante interpolación, mientras el corredor se evalúa en los instantes de las muestras guardadas. Por eso una puerta puede fallar aunque las muestras registradas permanezcan dentro del corredor. El error longitudinal mayor de 10 cm se comprobó como diagnóstico adicional y no se observó; no forma parte de la definición del corredor.

Las siguientes ventanas indican **dónde aparece al menos una salida**, y un mismo episodio puede aparecer en varias filas. El arranque se define aquí como t < 16 s, la ventana intermedia como 16 ≤ t ≤ 56 s y el final como t > 56 s. Son ventanas de auditoría, no todas coinciden exactamente con las fases propias de cada referencia.

| Trayectoria | Salida total | t < 16 s | 16–56 s | t > 56 s | Puerta fallada |
|---|---:|---:|---:|---:|---:|
| descent | 59/60 | 59/60 | 7/60 | 0/60 | 0/60 |
| combined | 59/60 | 59/60 | 7/60 | 0/60 | 0/60 |
| overlap_left | 59/60 | 59/60 | 36/60 | 0/60 | 53/60 |
| progressive_spiral | 60/60 | 59/60 | 0/60 | 58/60 | 0/60 |

En total, 236 episodios presentan salida vertical antes de 16 s, 50 durante 16–56 s y 58 después de 56 s. Los recuentos se solapan. Esto muestra que el arranque es frecuente como origen de incumplimiento, pero no explica por sí solo las salidas posteriores ni prueba la causa dinámica. La espiral tiene una segunda zona de incumplimientos al final y el giro simultáneo presenta muchos fallos en la puerta y la ventana intermedia.

## Diferencias emparejadas durante la maniobra

Cada celda muestra mediana e intervalo intercuartílico, en mm, de `otro predictor − zero` para diez semillas emparejadas. Positivo indica un pico vertical menor con zero. `descent`, `combined` y `overlap_left` utilizan el pico en el descenso de 24–40 s. La espiral utiliza la fase `turn_cruise_1`, 16–56 s. Las desviaciones estándar, medias y extremos figuran en `paired_distribution.csv`.

| Trayectoria | Planta | calibrated − zero | generic − zero | Zero menor |
|---|---|---:|---:|---:|
| descent | nominal | 2.127 [2.050, 2.167] | 3.712 [3.654, 3.808] | 10/10 frente a cada uno |
| descent | servo degradado | 3.041 [2.930, 3.100] | 5.230 [5.069, 5.300] | 10/10 frente a cada uno |
| combined | nominal | 2.127 [2.050, 2.167] | 3.712 [3.654, 3.808] | 10/10 frente a cada uno |
| combined | servo degradado | 3.041 [2.930, 3.100] | 5.230 [5.069, 5.300] | 10/10 frente a cada uno |
| overlap_left | nominal | 2.017 [1.937, 2.064] | 3.517 [3.470, 3.635] | 10/10 frente a cada uno |
| overlap_left | servo degradado | 2.895 [2.792, 2.969] | 4.977 [4.842, 5.077] | 10/10 frente a cada uno |
| progressive_spiral | nominal | 2.334 [1.642, 2.458] | 3.591 [3.165, 3.893] | 10/10 frente a cada uno |
| progressive_spiral | servo degradado | 2.936 [2.257, 3.109] | 4.467 [3.485, 4.647] | 10/10 frente a cada uno |

`descent` y `combined` comparten la referencia y los resultados hasta 40 s, por lo que sus filas son la misma evidencia durante esa fase. Las semillas también se reutilizan entre trayectorias y plantas. Estas diferencias usan pesos compartidos y horizonte de 2 s, y no establecen superioridad universal ni una relación causal. La selección de estas trayectorias fue posterior al análisis anterior, por lo que esta ampliación se interpreta como exploratoria.

## Reproducción y validación

El script `scripts/audit_trajectory_phases.py` calcula la referencia, reproduce la convención de tangente lateral utilizada por `spatial_metrics.evaluate` y comprueba en cada episodio que la fracción de salida coincide con la métrica original antes de escribir el resultado. Las tablas y recuentos están en `outputs/rail-nocturna-acotada-v1/audit-phase-v1/`. Los fallos de puertas se revisaron también individualmente a partir de los `spatial_metrics.json` de los episodios.
