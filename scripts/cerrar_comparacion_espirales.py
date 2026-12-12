"""Audit and compare paired spiral episodes for the paper."""
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path.cwd()
OUT = ROOT / 'outputs/paper-spiral-audit-v1'
CASES = [('late', 'rail-spiral-late-v1', 'spiral_late_smooth'),
         ('symmetric', 'rail-spiral-symmetric-v1', 'spiral_symmetric')]


def read(path):
    with path.open(newline='', encoding='utf8') as f:
        return list(csv.DictReader(f))


def write(path, rows):
    with path.open('w', newline='', encoding='utf8') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    records = []
    source_hashes = {}
    for label, campaign, case in CASES:
        root = ROOT / 'outputs' / campaign
        source_hashes[campaign] = {name: hashlib.sha256((root/name).read_bytes()).hexdigest()
                                   for name in ('manifest.json', 'trials.csv')}
        rows = read(root/'trials.csv')
        keys = {(r['plant'], r['seed'], r['predictor']) for r in rows}
        if len(rows) != 60 or len(keys) != 60 or any(r['completed'] != 'True' or r['failure'] for r in rows):
            raise ValueError(f'Invalid campaign {campaign}')
        for r in rows:
            folder = root/'trials'/case/Path(r['plant']).stem/r['predictor']/r['weight']/f"h{r['horizon']}"/r['seed']/case/'plant_0'/r['seed']/'0'
            with (folder/'truth.jsonl').open(encoding='utf8') as f:
                states = [json.loads(line) for line in f]
            meta = json.loads((folder/'metadata.json').read_text())
            spatial = json.loads((folder/'spatial_metrics.json').read_text())
            t = np.array([s['time_s'] for s in states])
            z = np.array([s['position_world_m'][2] for s in states])
            u = np.clip((t-16)/40, 0, 1)
            depth = .25*(u**4*(15-24*u+10*u*u) if label == 'late' else 10*u**3-15*u**4+6*u**5)
            err = z-(meta['reference']['start'][2]-depth)
            if not np.isclose(np.max(abs(err)),float(r['vertical_peak_m']),atol=1e-8):
                raise ValueError(f'Reference mismatch {folder}')
            result = {'profile':label,'plant':r['plant'],'seed':r['seed'],'predictor':r['predictor'],
                      'complete':r['completed'],'corridor_and_gates':r['corridor_success'],
                      'corridor_violation_fraction':r['corridor_violation_fraction'],
                      'gate_failed':any(not g['within_tolerance'] for g in spatial['gates']),
                      'motor_variation':r['motor_variation'],'rail_limit_fraction':r['rail_limit_fraction'],
                      'trace':str(folder.relative_to(ROOT))}
            for name, mask in [('active',(t>=16)&(t<=56)),('final',t>56)]:
                e = err[mask]
                result[name+'_peak_m'] = float(np.max(abs(e)))
                result[name+'_rmse_m'] = float(np.sqrt(np.mean(e*e)))
            records.append(result)
    indexed = {(r['profile'],r['plant'],r['seed'],r['predictor']):r for r in records}
    pairs=[]
    for r in records:
        if r['profile'] != 'late': continue
        q=indexed['symmetric',r['plant'],r['seed'],r['predictor']]
        pairs.append({'plant':r['plant'],'seed':r['seed'],'predictor':r['predictor'],
                      **{name+'_symmetric_minus_late_mm':1000*(q[name]-r[name])
                         for name in ('active_peak_m','active_rmse_m','final_peak_m','final_rmse_m')}})
    combined = read(OUT/'corridor_trials.csv')
    if len(combined)!=240: raise ValueError('Expected 240 audited cases')
    flag=lambda r,k: str(r[k]).lower()=='true'
    counts = {'episodes':len(combined),'completed':sum(flag(r,'completed') for r in combined),
              'corridor_pass':sum(not flag(r,'corridor_violation') for r in combined),
              'gates_pass':sum(not flag(r,'gate_failed') for r in combined),
              'both_pass':sum(not flag(r,'corridor_violation') and not flag(r,'gate_failed') for r in combined),
              'corridor_fail':sum(flag(r,'corridor_violation') for r in combined),
              'gate_fail':sum(flag(r,'gate_failed') for r in combined),
              'both_fail':sum(flag(r,'corridor_violation') and flag(r,'gate_failed') for r in combined),
              'gates_only_fail':sum(not flag(r,'corridor_violation') and flag(r,'gate_failed') for r in combined)}
    write(OUT/'spiral_trials.csv',records)
    write(OUT/'matched_spirals.csv',pairs)
    (OUT/'counts.json').write_text(json.dumps(counts,indent=2)+'\n')
    (OUT/'sources.json').write_text(json.dumps(source_hashes,indent=2)+'\n')
    print(json.dumps(counts,indent=2))
    print('Matched spiral comparisons:',len(pairs))

if __name__=='__main__': main()
