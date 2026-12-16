"""Exploratory paired hydrodynamic mismatch campaign."""
import argparse
import csv
import hashlib
import json
import traceback
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
from pathlib import Path

import paper_followup as base

ROOT = Path(__file__).resolve().parent / 'hydro_uncertainty_v2'
# (drag, added inertia). One family changes at a time.
FACTORS = {'drag_low': (0.8, 1.), 'drag_high': (1.2, 1.),
           'added_low': (1., 0.8), 'added_high': (1., 1.2)}
np = base.np


def jobs(smoke=False):
    return [(case, route, predictor, seed, weights)
            for case in FACTORS
            for route in ('combined', 'overlap_left')
            for predictor in ('zero', 'calibrated')
            for weights in ('shared', 'both')
            for seed in ((301,) if smoke else range(17001, 17006))]


def signature():
    digest = hashlib.sha256(base.fingerprint().encode())
    digest.update(Path(__file__).read_bytes())
    digest.update((base.REPO/'configs/bluerov2_reference.yaml').read_bytes())
    return digest.hexdigest()


def perturb(model, case):
    drag, added = FACTORS[case]
    names = ('drag_linear_v','drag_quadratic_v','drag_linear_w','drag_quadratic_w')
    changes = {k: tuple(drag*x for x in getattr(model,k)) for k in names}
    return replace(model, added_mass=tuple(added*x for x in model.added_mass), **changes)


def run(job, root, sig, smoke):
    case, route, predictor, seed, weights = job
    dest = root / case / base.job_id(job)
    dest.mkdir(parents=True,exist_ok=True)
    marker = dest/'result.json'
    if marker.exists():
        old = json.loads(marker.read_text())
        if old['signature'] != sig or old['job'] != list(job):
            raise ValueError(f'Incompatible result {marker}')
        if old['status']=='completed' and all((dest/f).is_file() for f in
                ('states.npz','metrics.json','controller_log.json')):
            return old
    row = dict(job=list(job),signature=sig)
    try:
        model = base.load_config(base.REPO/base.PLANTS[0])
        plant = perturb(model,case)
        ref = base.trajectory_set()[route]
        controller = base.make(model,predictor,weights,10)
        cfg = base.TrialCfg(duration_s=.2 if smoke else 64, seed=seed,
            sensors=base.SensorCfg(position_std_m=.005, position_delay_s=.08,
                velocity_filter_s=.5, attitude_std_rad=0, gyro_std_rad_s=0, encoder_std_m=0),
            command_delay_s=.04, computation_latency_s=.02)
        trial = base.run_trial(plant,cfg,ref,controller,controller_name=dest.name)
        if trial.failure or trial.status!='completed':
            raise RuntimeError(f'{trial.status}: {trial.failure}')
        t = np.array([s['time_s'] for s in trial.states])
        pos = np.array([s['position_world_m'] for s in trial.states])
        target = ref.preview(t)[0]
        error = pos-target
        if not np.isfinite(error).all() or abs(t[-1]-cfg.duration_s)>1e-6:
            raise ValueError('Incomplete or invalid trace')
        np.savez_compressed(dest/'states.npz',t=t,position=pos,reference=target,error=error,
            rail=[s['rail_position_m'] for s in trial.states],
            motors=[a['applied_motors'] for a in trial.actions],compute_s=trial.computation_s)
        base.save(dest/'controller_log.json',trial.controller_log)
        extra, spatial = ({},{}) if smoke else base.metrics(trial,t,error,route)
        base.save(dest/'metrics.json',spatial)
        row.update(status='completed',samples=len(t),full_peak_mm=float(max(abs(error[:,2]))*1000),
                   solver_status=dict(Counter(v['solver_status'] for v in trial.controller_log)),**extra)
    except Exception:
        row.update(status='failed',traceback=traceback.format_exc())
    base.save(marker,row)
    return row


def analyze(root, sig):
    results = {}
    for job in jobs():
        case, route, predictor, seed, weights = job
        key = job
        path = root / case / base.job_id(key) / 'result.json'
        if path.exists():
            row = json.loads(path.read_text())
            if row['signature'] != sig or row['job'] != list(key):
                raise ValueError(f'Incompatible result {path}')
            results[job] = row
    base.save(root/'summary.json',list(results.values()))
    with (root / 'paired.csv').open('w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['case','route','seed','weights','metric','zero','calibrated','calibrated_minus_zero'])
        for case, route, predictor, seed, weights in sorted(results):
            if predictor != 'zero':
                continue
            other = (case, route, 'calibrated', seed, weights)
            a, b = results[(case, route, predictor, seed, weights)], results.get(other)
            if a['status'] != 'completed' or not b or b['status'] != 'completed':
                continue
            for metric in ('active_peak_mm','active_rmse_mm','after24_peak_mm',
                           'full_peak_mm','gate_passes','motor_command_total_variation',
                           'maneuver_peak_mm','corridor_all_time','rail_limit_fraction'):
                w.writerow([case,route,seed,weights,metric,a[metric],b[metric],b[metric]-a[metric]])
    print(f'{len(results)}/{len(jobs())} records; {sum(r["status"] != "completed" for r in results.values())} failures. Paired results: {root / "paired.csv"}')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--workers', type=int, default=6)
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--analyze', action='store_true')
    args = parser.parse_args()
    if args.workers < 1:
        parser.error('workers must be positive')
    root = ROOT / ('smoke' if args.smoke else 'campaign')
    root.mkdir(parents=True, exist_ok=True)
    sig = signature()
    manifest = root / 'manifest.json'
    payload = {'signature':sig, 'factors':FACTORS, 'jobs':jobs(args.smoke),
               'note':'Plant factors [drag, added inertia]. Controller nominal. Exploratory factors, not measured bounds.'}
    if manifest.exists() and json.loads(manifest.read_text()) != json.loads(json.dumps(payload)):
        raise RuntimeError('Existing campaign has incompatible code or settings')
    base.save(manifest, payload)
    if args.analyze:
        if args.smoke:
            parser.error('smoke results are excluded from analysis')
        analyze(root, sig)
        return
    failed = 0
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(run, j, root, sig, args.smoke):j for j in jobs(args.smoke)}
        for i, future in enumerate(as_completed(futures), 1):
            result = future.result()
            if result['status'] != 'completed':
                failed += 1
                print(result['traceback'], flush=True)
            print(f'{i}/{len(futures)} {futures[future]} {result["status"]}', flush=True)
    if not args.smoke:
        analyze(root, sig)
    if failed:
        raise SystemExit(f'{failed} failed')


if __name__ == '__main__':
    main()
