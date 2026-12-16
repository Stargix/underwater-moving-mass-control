# Diagnóstico de trazas y figuras propuestas

Se han leído trazas existentes, sin nuevas simulaciones. Las figuras de esta carpeta son propuestas para revisión, aún no se ha maquetado el manuscrito ni comprobado su legibilidad a escala final. Los PDF son vectoriales.

## Inspección de los dos casos

Para evitar elegir visualmente el resultado más favorable, se seleccionó la menor semilla de la planta nominal con al menos un predictor que sale del corredor en la ventana pertinente. El informe `trace_selection_and_values.json` registra el predictor y semilla de cada traza elegida. También se inspeccionaron las 120 trazas de las dos familias y se guardó `failure_window_peaks.csv`.

* Giro durante descenso. En las 60 trazas, el máximo absoluto de error vertical entre 16 y 56 s ocurre entre 34.40 y 35.58 s. En ese instante, el carro está a menos de 2 mm del extremo del carril en 60/60 trazas. En 36/60, ese máximo supera 4 cm. Ejemplo `generic`, nominal, semilla 17001: a 34.64 s el error es +4.066 cm, el carro está en +69.983 mm frente a un límite de +70 mm y el cabeceo es +13.335°. La proximidad al tope es una observación de la planta, no prueba que el tope cause la diferencia entre predictores ni que haya saturación de los propulsores.
* Espiral progresiva. En las 60 trazas, el máximo de error vertical posterior a 56 s ocurre en la última muestra, a 64 s. En 58/60 excede 4 cm. Ninguna tiene el carro a menos de 2 mm de un tope en ese instante; la distancia mediana al tope más próximo es 33.34 mm. Ejemplo `calibrated`, nominal, semilla 17001: +4.257 cm a 64 s, posición del carro +38.453 mm y cabeceo +6.396°. La coincidencia con el final de la referencia motiva examinar la parada, pero no demuestra por sí sola qué mecanismo causa el error.

## Figuras

1. `fig1_vehicle_atlas.pdf`: esquema conceptual, cuatro referencias de la campaña de trayectorias y perfiles de profundidad. La escala vertical se exagera ocho veces y las curvas son referencias, no recorridos reales. Los puntos marcan 24, 40 y 56 s, que no son necesariamente límites de maniobra en todas las referencias.
2. `fig2_paired_and_traces.pdf`: diferencias de pico vertical por fase y dos ejemplos de posición del carro, cabeceo y error firmado. Cada punto superior es una semilla, no una planta nueva. `descent` y `combined` comparten la fase de descenso. Las trazas muestran la planta nominal y la semilla indicada, no representan todos los casos.
3. `fig3_tuning_horizon.pdf`: diferencias emparejadas en tres ventanas para el escenario `combined` y la evolución adaptativa de un piloto anterior. Los pesos seleccionados proceden de una pequeña rejilla de desarrollo; la señal adaptativa corresponde a otra campaña. Los paneles de diferencias comparten escala vertical.

Las 392 ejecuciones que se suelen sumar incluyen 32 de desarrollo y campañas que usan las mismas semillas en distintas condiciones. No son 392 vehículos ni evidencias estadísticamente independientes. El pico global de las dos maniobras previas quedó dominado por el arranque; los resultados de ventanas por fase responden a preguntas diferentes.

## Alcance de literatura

No se ha establecido una brecha que permita afirmar que la literatura presupone universalmente que un predictor más fiel mejora el seguimiento o que solo usa el error pico global. Por ejemplo, Chai y colaboradores estudian MPC adaptativo de profundidad con masa móvil y restricciones: https://www.sciencedirect.com/science/article/abs/pii/S0029801826001393. El estudio actual puede describirse como una comparación acotada del efecto de predictor, horizonte y pesos en el simulador provisional. Hace falta una revisión sistemática mayor para afirmar novedad frente a todos los trabajos próximos.

## Reproducción

Ejecutar desde la raíz del proyecto con `PYTHONPATH=src:scripts`: `python scripts/rail_failure_audit.py` y `python scripts/rail_failure_figures.py`. Ambos scripts leen resultados locales ya existentes. La generación escribe las figuras en `outputs/rail-paper-figures-v2/`; la salida de esa carpeta puede regenerarse. No se ha modificado `paper/main.tex`.
