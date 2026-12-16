"""Audit and index the frozen campaign with the replacement spiral."""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from campana_nocturna_acotada import trajectory_set
from evaluar_espiral_tardia import replacement

ROOT = Path(__file__).resolve().parents[1] / 'outputs'
OUT = Path(__file__).resolve().parents[1] / 'outputs/paper-spiral-audit-v1'

def read(path):
    with path.open(newline='', encoding='utf8') as f:
        return list(csv.DictReader(f))

def main():
    old = ROOT / 'rail-nocturna-acotada-v1'
    new = ROOT / 'rail-spiral-late-v1'
    rows = [(r, old) for r in read(old/'trials.csv') if r['case'] != 'progressive_spiral']
    rows += [(r, new) for r in read(new/'trials.csv')]
    assert len(rows) == 240
    keys = {(r['case'], r['plant'], r['predictor'], r['seed']) for r, _ in rows}
    assert len(keys) == 240 and all(r['completed'] == 'True' and not r['failure'] for r, _ in rows)
    refs = trajectory_set()
    refs.pop('progressive_spiral')
    refs.update(replacement())
    audited = []
    for row, root in rows:
        case, seed = row['case'], row['seed']
        folder = root/'trials'/case/Path(row['plant']).stem/row['predictor']/row['weight']/f"h{row['horizon']}"/seed/case/'plant_0'/seed/'0'
        with (folder/'truth.jsonl').open() as f:
            states = [json.loads(line) for line in f]
        times = np.array([s['time_s'] for s in states])
        z = np.array([s['position_world_m'][2] for s in states])
        ref = refs[case]
        err = z - (ref.start[2] - np.array([ref._components(t)[4] for t in times]))
        assert np.isclose(np.max(np.abs(err)), float(row['vertical_peak_m']), atol=1e-8)
        windows = {'active': (times >= 16) & (times <= 56), 'final': times > 56}
        entry = dict(row, source=str(root), trace=str(folder))
        for name, mask in windows.items():
            entry[name+'_peak_m'] = float(np.max(np.abs(err[mask])))
            entry[name+'_rmse_m'] = float(np.sqrt(np.mean(err[mask]**2)))
        audited.append(entry)
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT/'trials_audited.csv').open('w', newline='', encoding='utf8') as f:
        writer = csv.DictWriter(f, fieldnames=audited[0].keys()); writer.writeheader(); writer.writerows(audited)
    fig = plt.figure(figsize=(10, 8), layout='constrained')
    for i, (case, ref) in enumerate(refs.items(), 1):
        ax = fig.add_subplot(2, 2, i, projection='3d')
        p, _ = ref.preview(np.linspace(0, 64, 321)); p -= p[0]; p[:,2] *= -1
        ax.plot(*p.T, color='#0072b2'); ax.plot(p[:,0], p[:,1], np.zeros(len(p)), ':', color='.7')
        ax.scatter(*p[0], color='black', s=12); ax.scatter(*p[-1], color='black', marker='s', s=12)
        ax.set_box_aspect(np.maximum(np.ptp(p, axis=0), [1.5, 1.5, .25])*[1, 1, 8])
        ax.invert_zaxis(); ax.view_init(elev=25, azim=-65)
        ax.set(xlabel='x (m)', ylabel='y (m)', zlabel='Depth (m)', title=f'({chr(96+i)}) {case}')
    fig.savefig(OUT/'atlas.png', dpi=180); fig.savefig(OUT/'atlas.pdf')
    print('Audited', len(audited), 'episodes. Outputs:', OUT)

if __name__ == '__main__': main()
