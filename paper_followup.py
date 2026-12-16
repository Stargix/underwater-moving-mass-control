"""Exploratory follow-up to the moving-mass predictor study (WSL)."""
import argparse
import csv
import hashlib
import json
import os
import sys
import traceback
import subprocess
from collections import Counter
from time import perf_counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
from pathlib import Path

for key in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[key] = '1'

import numpy as np

REPO = Path(__file__).resolve().parent
sys.path[:0] = [str(REPO / 'src'), str(REPO / 'scripts')]
from run_rail_predictor_study import references, PLANTS
from campana_nocturna_acotada import trajectory_set
from rov_mjlab.controllers.independent_tuning import make
from rov_mjlab.controllers.nmpc import NonlinearMPCController
from rov_mjlab.controllers.mpc import MPCSettings
from rov_mjlab.controllers.mpc_predictor import ReducedPredictor
from rov_mjlab.experiments import TrialCfg, run_trial
from rov_mjlab.params import load_config
from rov_mjlab.spatial_metrics import evaluate
from rov_mjlab.sensors import SensorCfg

HERE = Path(__file__).resolve().parent
OUT = HERE / 'paper_followup_v2'
BLOCKS = ('overlap', 'buoyancy', 'nmpc')

def fingerprint():
    digest = hashlib.sha256()
    files = [Path(__file__), HERE/'campana_nocturna_acotada.py',
             REPO/'scripts/run_rail_predictor_study.py', REPO/'scripts/run_spatial_benchmark.py',
             *(REPO/p for p in PLANTS), *sorted((REPO/'src/rov_mjlab').rglob('*.py'))]
    for path in files:
        digest.update(str(path).encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()

def save(path, data):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False, default=lambda x: x.tolist()))
    tmp.replace(path)

def metrics(trial, t, error, route):
    spatial = evaluate(trial, .05, .04, .10, 1.)
    z = error[:,2]*1000
    result = dict(gates=len(spatial['gates']),
                  gate_passes=sum(g['within_tolerance'] for g in spatial['gates']),
                  vertical_ok=bool(max(abs(z)) <= 40))
    for key in ('rail_limit_fraction','motor_command_total_variation','motor_saturation_fraction',
                'corridor_all_time','deadline_misses'):
        result[key] = spatial[key]
    windows = {'active':(24,40 if route=='overlap_left' else 56),
               'maneuver':(16,56), 'after24':(24,64), 'stop':(56,64)}
    if t[-1] >= 79.99:
        windows['hold'] = (64,80)
    for name,(start,end) in windows.items():
        values = z[(t>=start-1e-8)&(t<=end+1e-8)]
        result[name+'_peak_mm'] = float(max(abs(values)))
        result[name+'_rmse_mm'] = float(np.sqrt(np.mean(values**2)))
    return result, spatial

class TimedNonlinearMPC(NonlinearMPCController):
    """Record the nonlinear optimization time expected by the shared control loop."""
    def _solve_plan(self, initial, targets, deadline):
        started = perf_counter()
        result = super()._solve_plan(initial, targets, deadline)
        self._solve_timing = {'quadratic_s': 0.0, 'solver_s': perf_counter() - started}
        return result

def make_nmpc(plant, predictor):
    return TimedNonlinearMPC(plant, settings=MPCSettings(solver_budget_s=0.5, max_iterations=60),
        predictor=ReducedPredictor(plant, rail_lag_s=0.0 if predictor == 'zero' else 0.1751145493))

def jobs_for(block, seeds):
    if block == 'overlap':
        return [(block, 'overlap_left', p, plant, seed, 'both') for p in ('zero', 'calibrated') for plant in range(2) for seed in seeds]
    if block == 'buoyancy':
        return [(block, 'combined', p, 0, seed, buoy) for p in ('zero', 'calibrated') for buoy in ('intermediate', 'neutral') for seed in seeds]
    if block == 'nmpc':
        return [(block, route, p, plant, seed, method) for route in ('combined','overlap_left') for p in ('zero','calibrated') for plant in range(2) for seed in seeds for method in ('mpc','nmpc')]
    raise ValueError(block)

def job_id(job):
    return '_'.join(map(str, job))

def run(job, root, signature, smoke):
    block, route, predictor, plant_id, seed, variant = job
    dest = root / block / job_id(job)
    marker = dest / 'result.json'
    if marker.exists():
        previous = json.loads(marker.read_text())
        if previous.get('signature') != signature or previous['job'] != list(job):
            raise RuntimeError(f'Existing result uses a different script: {dest}')
        if previous.get('status') == 'completed' and all((dest/name).is_file() for name in ('states.npz','controller_log.json','metrics.json')):
            return previous
    dest.mkdir(parents=True, exist_ok=True)
    try:
        plant = load_config(REPO / PLANTS[plant_id])
        if block == 'buoyancy':
            plant = replace(plant, volume=(plant.mass + (0.0375 if variant == 'intermediate' else 0.0)) / plant.water_density)
        model = plant if block == 'buoyancy' else load_config(REPO / PLANTS[0])
        ref = trajectory_set()[route]
        if block == 'nmpc' and variant == 'nmpc':
            controller = make_nmpc(model, predictor)
        else:
            controller = make(model, predictor, variant if block == 'overlap' else 'shared', 10)
        settings = TrialCfg(duration_s=.2 if smoke else 80 if block == 'buoyancy' else 64, seed=seed,
            sensors=SensorCfg(position_std_m=.005, position_delay_s=.08, velocity_filter_s=.5,
                attitude_std_rad=0, gyro_std_rad_s=0, encoder_std_m=0),
            command_delay_s=.04, computation_latency_s=.02)
        trial = run_trial(plant, settings, ref, controller, controller_name=job_id(job))
        if trial.failure or trial.status != 'completed':
            raise RuntimeError(f'{trial.status}: {trial.failure}')
        t = np.array([v['time_s'] for v in trial.states])
        position = np.array([v['position_world_m'] for v in trial.states])
        expected = ref.preview(t)[0]
        error = position - expected
        timing = np.array(trial.computation_s)
        if not np.isfinite(error).all() or abs(t[-1]-settings.duration_s)>1e-6:
            raise ValueError('Invalid or incomplete trace')
        if block=='buoyancy' and not smoke:
            np.testing.assert_allclose(expected[3200:], np.broadcast_to(expected[3200], expected[3200:].shape), atol=1e-9, rtol=0)
        np.savez_compressed(dest/'states.npz', t=t, position=position, reference=expected,
                            error=error, compute_s=timing,
                            motors=[v['applied_motors'] for v in trial.actions],
                            rail=[v['rail_position_m'] for v in trial.states])
        save(dest/'controller_log.json', trial.controller_log)
        extra, spatial = ({},{}) if smoke else metrics(trial,t,error,route)
        save(dest/'metrics.json', spatial)
        status = Counter(v['solver_status'] for v in trial.controller_log)
        result = dict(job=list(job), status='completed', samples=len(t), signature=signature,
            full_peak_mm=float(np.max(abs(error[:,2]))*1000),
            final_z_error_mm=float(error[-1,2]*1000),
            controller_p95_ms=float(np.percentile(timing,95)*1000),
            controller_max_ms=float(max(timing)*1000),
            solver_status=dict(status), **extra)
        save(marker,result)
        return result
    except Exception:
        result = dict(job=list(job), status='failed', signature=signature, traceback=traceback.format_exc())
        save(marker,result)
        return result

def campaign(blocks, smoke=False):
    return [job for b in blocks for job in jobs_for(b, (301,) if smoke else
            ((301,302) if b=='nmpc' else range(17001,17011)))]

def analyze(root, signature):
    rows = []
    for job in campaign(BLOCKS):
        marker = root/job[0]/job_id(job)/'result.json'
        if marker.exists():
            row = json.loads(marker.read_text())
            if row['signature']!=signature or row['job']!=list(job):
                raise ValueError(f'Incompatible result: {marker}')
            rows.append(row)
    save(root/'summary.json',rows)
    fields = sorted(set().union(*(r.keys() for r in rows))-{'job','signature','traceback'})
    with (root/'summary.csv').open('w',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(['block','route','predictor','plant','seed','variant']+fields)
        for r in rows:
            writer.writerow(r['job']+[r.get(k) for k in fields])
    done = {tuple(r['job']):r for r in rows if r['status']=='completed'}
    audit = REPO/'outputs/paper-spiral-audit-v1/trials_audited.csv'
    with audit.open() as f:
        baseline = {(r['predictor'],PLANTS.index(r['plant']),int(r['seed'])):r
                    for r in csv.DictReader(f) if r['case']=='overlap_left'}
    if len(baseline)!=60:
        raise ValueError('Expected 60 archived overlap trials')
    with (root/'paired.csv').open('w',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(['block','route','predictor','plant','seed','variant','contrast','metric','value','baseline','delta'])
        def pair(label,metric,x,y):
            writer.writerow([*key,label,metric,x,y,x-y])
        for key,r in done.items():
            block,route,p,plant,seed,variant=key
            other=(block,route,'zero',plant,seed,variant)
            if p=='calibrated' and other in done:
                for metric in ('active_peak_mm','after24_peak_mm','final_z_error_mm'):
                    pair('calibrated-zero',metric,r[metric],done[other][metric])
            if block=='overlap':
                base=baseline[p,plant,seed]
                for metric,field,scale in [('active_peak_mm','descent_phase_peak_m',1000),
                        ('after24_peak_mm','peak_from_24_s_m',1000),
                        ('motor_command_total_variation','motor_variation',1),('gate_passes','gate_passes',1)]:
                    pair('both-shared',metric,r[metric],float(base[field])*scale)
            elif block=='buoyancy':
                with np.load(HERE/'stop_check'/f'{seed}_{p}.npz') as base:
                    z=base['vertical_mm']
                    pair(variant+'-original','hold_peak_mm',r['hold_peak_mm'],max(abs(z)))
                    pair(variant+'-original','final_z_error_mm',r['final_z_error_mm'],z[-1])
            elif variant=='nmpc' and (*key[:-1],'mpc') in done:
                for metric in ('active_peak_mm','active_rmse_mm','motor_command_total_variation','controller_p95_ms','gate_passes'):
                    pair('nmpc-mpc',metric,r[metric],done[(*key[:-1],'mpc')][metric])
    curves = []
    for row in csv.DictReader(audit.open()):
        if row['case'] != 'overlap_left':
            continue
        trace = REPO/'outputs'/row['trace'].split('/outputs/',1)[1]/'truth.jsonl'
        states = [json.loads(line) for line in trace.open()]
        t = np.array([v['time_s'] for v in states])
        z = np.array([v['position_world_m'][2] for v in states])
        u = np.clip((t-24)/16,0,1)
        error = abs(z+3+.25*u**3*(10-15*u+6*u*u))*1000
        peak = float(np.max(error[(t>=16-1e-9)&(t<=56+1e-9)]))
        curves.append((row['predictor'],row['plant'],peak))
    with (root/'corridor_sensitivity.csv').open('w',newline='') as f:
        writer=csv.writer(f); writer.writerow(['predictor','plant','tolerance_mm','passed','total','window'])
        for p in ('zero','calibrated','generic'):
            for plant in sorted({r[1] for r in curves}):
                peaks=[r[2] for r in curves if r[:2]==(p,plant)]
                for threshold in range(30,61):
                    writer.writerow([p,plant,threshold,sum(x<=threshold for x in peaks),len(peaks),'16-56s vertical only'])
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1,2,figsize=(8,3),sharey=True,layout='constrained')
    for ax,plant in zip(axes,sorted({r[1] for r in curves})):
        for p in ('zero','calibrated','generic'):
            peaks=[r[2] for r in curves if r[:2]==(p,plant)]
            ax.plot(range(30,61),[100*sum(x<=v for x in peaks)/len(peaks) for v in range(30,61)],label=p)
        ax.axvline(40,color='0.5',linestyle=':')
        ax.set(title=Path(plant).stem,xlabel='Vertical tolerance (mm)',ylim=(-3,103))
    axes[0].set_ylabel('Runs within tolerance (%)')
    axes[1].legend()
    fig.savefig(root/'corridor_sensitivity.pdf')
    fig.savefig(root/'corridor_sensitivity.png',dpi=180)
    plt.close(fig)
    print(f'Analyzed {len(rows)} follow-up jobs; failures: {sum(r["status"] != "completed" for r in rows)}. Corridor curve: {root / "corridor_sensitivity.csv"}')

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--block',choices=['overlap','buoyancy','nmpc','all','analyze'],default='all')
    parser.add_argument('--workers',type=int,default=6)
    parser.add_argument('--smoke',action='store_true')
    args=parser.parse_args()
    if args.workers<1:
        parser.error('workers must be positive')
    root = OUT / ('smoke' if args.smoke else 'campaign')
    root.mkdir(parents=True, exist_ok=True)
    signature=fingerprint()
    if args.block=='analyze':
        if args.smoke:
            parser.error('smoke is excluded from analysis')
        analyze(root,signature)
        return
    blocks=BLOCKS if args.block=='all' else (args.block,)
    jobs=campaign(blocks,args.smoke)
    commit=subprocess.run(['git','-C',str(REPO),'rev-parse','HEAD'],capture_output=True,text=True,check=True).stdout.strip()
    manifest=root/'manifest.json'
    payload=dict(jobs=campaign(BLOCKS,args.smoke),signature=signature,repo_commit=commit,
                 smoke=args.smoke,plants=PLANTS,controller='nominal except informed buoyancy')
    if manifest.exists() and json.loads(manifest.read_text())!=json.loads(json.dumps(payload)):
        raise RuntimeError(f'Incompatible campaign: {manifest}')
    save(manifest,payload)
    failures=0
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures={pool.submit(run,j,root,signature,args.smoke):j for j in jobs}
        for i,f in enumerate(as_completed(futures),1):
            row=f.result()
            if row['status']!='completed':
                failures+=1
                if failures==1:
                    print(row['traceback'])
            print(f'{i}/{len(jobs)} {job_id(futures[f])}: {row["status"]}',flush=True)
    if not args.smoke:
        analyze(root,signature)
    if failures: raise SystemExit(f'{failures} jobs failed; inspect result.json')

if __name__=='__main__':
    main()
