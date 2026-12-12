# Contexto y estado del paper

Documento de trabajo para decidir y redactar el paper. El manuscrito `paper/main.tex` es un borrador anterior y no incorpora necesariamente todos los resultados de este documento. No se ha actualizado al preparar estas notas.

## Pregunta y contribución propuesta

Cómo cambia el seguimiento de un ROV subactuado simulado con dos propulsores horizontales y una masa móvil cuando el MPC utiliza diferentes predictores del carro, y cómo depende la comparación del horizonte, los pesos y la ventana temporal evaluada.

> We present a simulation-based study of carriage-actuator prediction in a moving-mass underwater vehicle. Under a common MPC design, we compare three actuator predictors across four time-indexed references and two simulated plants. We then examine how the comparison changes with a limited symmetric weight search, prediction horizon and evaluation window. The results show that predictor rankings and apparent differences depend on the controller design and the portion of the trajectory evaluated.

La aportación es una comparación empírica acotada y una evaluación por fases. El controlador usa un modelo reducido no lineal linealizado localmente para construir un problema cuadrático, por lo que debe describirse con precisión como MPC localmente linealizado. No se propone un algoritmo de control nuevo. El simulador usa un perfil provisional derivado del vehículo y parámetros hidrodinámicos de referencia. No hay un robot físico identificado ni pruebas en agua.

## Diseño de los experimentos

- **Predictores**. `zero` sin lag de primer orden, `calibrated` con constante aproximada 0.175 s ajustada a una planta simulada nominal, y `generic` de 0.25 s. La calibración no es física.
- **Trayectorias**. Descenso recto, `combined` con descenso y posterior ascenso/giro, giro durante descenso `overlap_left`, y espiral progresiva. Son referencias temporales, no un benchmark de seguimiento de caminos geométricos sin reloj. En el descenso inicial, `descent` y `combined` comparten referencia y trazas hasta 40 s.
- **Campaña de trayectorias**. 240 episodios, cuatro referencias, tres predictores, dos plantas y diez semillas 17001–17010. Se usaron pesos compartidos y horizonte de 2 s. Las nuevas trayectorias fueron elegidas después de analizar campañas anteriores, así que el estudio ampliado se interpreta como exploratorio.
- **Sintonización y horizonte**. 32 episodios de desarrollo y 120 independientes, solo en `combined`. Cuatro pesos candidatos por predictor, dos semillas de desarrollo y dos plantas. El criterio fue el pico global medio y ambos predictores eligieron la misma opción `both`. La evaluación usa diez semillas 17001–17010 en dos plantas. Se comparan pesos compartidos y seleccionados con horizonte de 2 s, y pesos compartidos con horizonte de 2.4 s. Reutilizar las semillas entre condiciones permite emparejar resultados, no crea observaciones independientes adicionales. No se ha cruzado la sintonización y el horizonte con las cuatro geometrías.
- **Ruido y temporización**. Ruido de posición de 5 mm de desviación estándar, demora de observación de posición de 80 ms, demora de mando simulada de 40 ms y latencia de cómputo simulada de 20 ms. Duración 64 s y control a 50 Hz. La campaña principal no aplica rechazos por tiempo medido en PC.

## Resultados auditados

En la campaña de 240, con pesos compartidos, `zero` tiene menor pico vertical en cada uno de los diez pares por planta y fase seleccionada frente a `calibrated` y `generic`. Diferencias medianas `otro − zero` en mm:

| Caso | Planta | Calibrated | Generic |
|---|---|---:|---:|
| Descenso / combined | Nominal | 2.13 | 3.71 |
| Descenso / combined | Servo degradado | 3.04 | 5.23 |
| Giro durante descenso | Nominal | 2.02 | 3.52 |
| Giro durante descenso | Servo degradado | 2.89 | 4.98 |
| Espiral progresiva | Nominal | 2.33 | 3.59 |
| Espiral progresiva | Servo degradado | 2.94 | 4.47 |

La fase es 24–40 s para los tres primeros casos y 16–56 s para la espiral. Descenso y combined no son evidencia independiente en 24–40 s. Ver [auditoría y dispersión](rail_auditoria_fases.md).

En `combined`, diferencia media de pico `calibrated − zero` durante 24–56 s, en mm:

| Configuración | Nominal | Servo degradado |
|---|---:|---:|
| Pesos compartidos, 2 s | +2.110 | +2.993 |
| Pesos seleccionados, 2 s | +0.090 | -0.043 |
| Pesos compartidos, 2.4 s | +0.135 | +0.053 |

En 24–64 s los valores correspondientes son +0.756/+2.957, +2.233/+1.946 y -0.190/-0.326 mm. La ventana puede modificar la diferencia y su signo. En los ajustes seleccionados y horizonte 2.4 s, el pico 24–64 es mayor que el pico 24–56 en cada episodio de ambas plantas y predictores, situándolo después de 56 s. Estos resultados no prueban equivalencia ni optimalidad. Ver [análisis por fases y actuadores](rail_sintonizacion_fases.md).

## Cumplimiento y diagnóstico

Los 240 episodios completaron la duración, pero solo 2 cumplieron conjuntamente corredor y puertas. Hubo 237 con salida del corredor, 53 con fallo de puerta y 52 con ambas. Las 237 salidas detectadas en muestras fueron verticales; no se detectaron salidas laterales de ±5 cm. Esto no demuestra control horizontal perfecto. El error longitudinal no forma parte del corredor estricto. La puerta utiliza interpolación y un caso falló puerta sin una muestra fuera del corredor.

Ventanas de auditoría no excluyentes: 236 episodios tuvieron salida antes de 16 s, 50 entre 16 y 56 s, y 58 después de 56 s. No atribuir todos los fallos al arranque. En `overlap_left` los 60 picos de error en 16–56 s coinciden con el carro a menos de 2 mm de un tope, pero la coincidencia no demuestra causalidad. En la espiral los 60 picos posteriores a 56 s ocurren en la última muestra y 58 superan 4 cm. Las trazas representativas se seleccionaron por criterio explícito, no como muestra estadísticamente típica. Ver [diagnóstico](rail_diagnostico_figuras.md).

La adaptación escalar se estudió en un piloto separado. Su estimación llegó a un límite impuesto y la predicción y el seguimiento no mejoraron siempre a la vez. El mecanismo por el que llegó al límite no está aislado. La instrumentación de tiempos procede de PC y pruebas de respaldo simplificadas. El percentil 95 no demuestra cumplimiento de plazos en hardware.

## Figuras candidatas y datos

- `paper/figure_candidates/fig1_vehicle_atlas.pdf`: esquema conceptual y referencias; profundidad mostrada con factor visual ×8.
- `paper/figure_candidates/fig2_paired_and_traces.pdf`: diferencias por fase en las cuatro trayectorias y trazas de dos casos nominales seleccionados.
- `paper/figure_candidates/fig3_tuning_horizon.pdf`: diferencias en ventanas de `combined`, dos plantas y adaptación de un piloto separado.
- `outputs/rail-nocturna-acotada-v1/audit-phase-v1/paired_distribution.csv` y `corridor_trials.csv`.
- `outputs/rail-independent-tuning-v1/audit-phase-v1/phase_trials.csv`, `paired_phases.csv` y `paired_summary.csv`.

Las figuras no se han revisado todavía insertadas y maquetadas en el PDF final. Son resultados de simulación y los ejemplos no deben presentarse como representativos de todos los casos. Los archivos `outputs/` son locales y no están garantizados en Git.

## Literatura y afirmaciones

Los trabajos próximos incluyen Chai et al., control predictivo adaptativo de profundidad con masa móvil y restricciones, https://www.sciencedirect.com/science/article/abs/pii/S0029801826001393; Bhat et al., MPC para maniobras de un AUV subactuado validado experimentalmente, https://doi.org/10.1002/rob.22218; y Cavanini et al., MPC para atraque con discusión de desajuste de actuadores, https://www.mdpi.com/2076-3417/11/10/4368. También hay trabajos sobre formulación de la dinámica de masa móvil, https://arxiv.org/abs/2510.25479.

Todavía no se ha establecido mediante revisión exhaustiva que exista una brecha universal, ni que la literatura asuma siempre que mayor fidelidad mejora el control o que solo evalúe picos globales. La contribución debe contrastarse con los trabajos más cercanos antes de afirmar novedad. Las semillas caracterizan ruido en condiciones simuladas, no nuevas realizaciones físicas del vehículo.

## Pendiente antes de cerrar

1. Revisar las figuras a escala real en un documento compilado y decidir cuáles incluir.
2. Completar una comparación bibliográfica específica y confirmar autores y afiliaciones.
3. Decidir si la evidencia es suficiente para el destino del paper. No se ha demostrado causalidad física, equivalencia, optimalidad ni rendimiento real en hardware.
4. Cuando el equipo lo decida, actualizar el manuscrito, comprobar referencias y cifras, compilar y revisar el número de páginas y la legibilidad.
