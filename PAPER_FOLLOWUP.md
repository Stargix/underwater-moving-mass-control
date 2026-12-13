# Paper study materials

This branch accompanies the simulated moving-mass vehicle study. The original
simulator and controller code are in src/rov_mjlab. The recorded study predates
this release and its principal archived analyses are in paper_data/.

The CSVs contain the audited 240-run reference comparison, paired summaries,
corridor results, the follow-up summary and paired hydrodynamic results. These
are derived tables. They do not include every original trace or the raw data
needed to regenerate all figures. Trace columns are relative to the original
outputs directory and those files are not distributed here.

paper_followup.py and hydro_uncertainty.py are adaptations of the original
follow-up scripts to this repository. Their experiment loops have passed brief
smoke tests. Full campaigns have not been rerun from this release. The follow-up
analysis expects prior archived traces under outputs/ and cannot reproduce all
figures from this checkout alone. The fingerprints are path-dependent and differ
from the original runs. See the paper for simulation assumptions.

From the repository root, after installing dependencies as in README.md:

    PYTHONPATH=src python paper_followup.py --block overlap --smoke --workers 2
    PYTHONPATH=src python hydro_uncertainty.py --smoke --workers 2

Smoke tests run truncated trials and cannot support scientific conclusions.
The acceleration-limited carriage prototype is not included in these archived
main results. Hardware validation has not been performed.
