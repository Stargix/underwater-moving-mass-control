# Paper draft and figures

This is a working draft. Author names, affiliations, venue requirements, full literature review and the final six-page layout remain to be completed. The draft has not been compiled: no LaTeX distribution was available in the WSL environment during preparation. Do not treat the PDF figures as final publication artwork until the complete manuscript is rendered and reviewed.

From the repository root, regenerate the vector figures and the numerical table from the saved local outputs:

```bash
PYTHONPATH=src /home/barrendeiro/projects/rov-mjlab/.venv/bin/python scripts/paper_rail_figures.py --output paper/figures
```

The saved outputs are local and not included in the Git repository. The checked-in PDFs and table are generated snapshots. Figure 1 is a conceptual schematic, not a mechanical drawing. Figure 2 displays paired seed outcomes; the repeated peak across the two maneuvers is not an independent repetition. Figure 3 shows solid nominal and dashed soft-servo horizon results, an exploratory two-seed weight grid, one adaptive trace and per-episode p95 timings; p95 does not prove deadline compliance.

After installing an IEEEtran-capable LaTeX distribution, run `pdflatex main.tex` twice from `paper/` and inspect all pages, cross references and the exact page count. The bibliography is a starting point and must be expanded, including current moving-mass MPC work, before submission. The draft avoids claiming that the experimental hypothesis explains causation or generalizes across vehicles.
