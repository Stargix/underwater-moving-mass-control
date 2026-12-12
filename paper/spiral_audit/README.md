# Spiral audit and reproducibility

The principal trajectory campaign contains 180 original descent, combined and overlap episodes and 60 late-asymmetric spiral episodes. The symmetric spiral is a separate exploratory sensitivity study. Each spiral has 3 predictors, 2 simulated plants and seeds 17001–17010. Shared seeds permit paired comparisons but are not independent vehicle realizations.

All 240 principal episodes completed. Corridor pass: 4/240. Gates pass: 187/240. Joint corridor and gate pass: 3/240. The 236 corridor failures and 53 gate failures overlap in 52 episodes. Windows are not mutually exclusive across an episode. The corridor is evaluated from t=0; 0 episodes had an observed corridor violation after 56 s. The gate check uses interpolation; corridor checks use saved samples.

`spiral_trials.csv` contains independently recomputed vertical errors and source paths for 120 episodes. `matched_spirals.csv` contains 60 symmetric-minus-asymmetric paired differences. Both profiles use the same heading reference, total depth and nominal timing, but their speed profiles and maximum descent rates differ. Conclusions remain descriptive; selection and sensitivity were exploratory. `paired_summary.csv` compares predictors using the common 24–40 s window for descent, combined and overlap and 16–56 s for the spiral. Descent and combined share the initial trajectory, so their matching rows are not independent evidence.

Rebuild from repository root with the project environment and local outputs available:

```bash
export PYTHONPATH=src:scripts
python scripts/integrar_espiral_final.py
python scripts/cerrar_figuras_espiral.py
python scripts/cerrar_comparacion_espirales.py
```

Generated files are written to `outputs/paper-spiral-audit-v1/`. Figure candidates are in `paper/figure_candidates/`. Raw `outputs/` are local and ignored by Git; their availability is required for regeneration. Hashes cover source manifests and summary CSVs, not every trace. Preserve the raw campaigns separately. The serialized reference metadata omits the Python subclass for the new spiral; rebuilding uses the explicit `LateDescentSpiral` implementation. The horizon and weight comparison uses combined only, and the adaptive panel is a separate development pilot.

This is simulation with provisional parameters and no physical validation. The symmetric trial does not prove equivalence, eliminate post-hoc selection, or establish a universal ranking. Review captions, bibliographic claims and figure readability in the final layout.
