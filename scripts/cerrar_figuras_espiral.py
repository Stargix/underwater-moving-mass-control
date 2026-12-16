"""Regenerate the audited paper figures using the selected smooth spiral."""
import csv
import importlib.util
import json
from pathlib import Path

import numpy as np
from evaluar_espiral_tardia import replacement

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(__file__).resolve().parents[1] / 'outputs/paper-spiral-audit-v1'
OLD = ROOT/'outputs/rail-nocturna-acotada-v1'
NEW = ROOT/'outputs/rail-spiral-late-v1'

def read(path):
    with path.open(newline='', encoding='utf8') as f:
        return list(csv.DictReader(f))

def write(path, rows):
    with path.open('w', newline='', encoding='utf8') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys()); writer.writeheader(); writer.writerows(rows)

def main():
    rows = read(OUT/'trials_audited.csv')
    new = [r for r in rows if r['case'] == 'spiral_late_smooth']
    assert len(new) == 60
    paired = [r for r in read(OLD/'paired_by_phase.csv') if r['case'] != 'progressive_spiral']
    lookup = {(r['plant'], r['seed'], r['predictor']): r for r in new}
    for plant in sorted({r['plant'] for r in new}):
        for seed in sorted({r['seed'] for r in new}):
            for method in ('calibrated', 'generic'):
                a, b = (lookup[plant, seed, m] for m in ('zero', method))
                paired.append({'case':'progressive_spiral','plant':plant,'seed':seed,
                    'comparison':f'shared_{method}_minus_zero','phase_metric':'active_peak_m',
                    'left_completed':'True','right_completed':'True',
                    'delta_m':float(b['active_peak_m'])-float(a['active_peak_m'])})
    write(OUT/'paired_by_phase.csv', paired)
    corridor = [r for r in read(OLD/'audit-phase-v1/corridor_trials.csv') if r['case'] != 'progressive_spiral']
    ref = replacement()['spiral_late_smooth']
    cached = None
    for row in new:
        folder = Path(row['trace'])
        states = [json.loads(line) for line in (folder/'truth.jsonl').open()]
        t = np.array([s['time_s'] for s in states])
        pos = np.array([s['position_world_m'] for s in states])
        if cached is None:
            target, velocity = ref.preview(t)
            speed = np.linalg.norm(velocity[:,:2],axis=1); valid=speed>1e-8
            tangent=np.zeros_like(velocity[:,:2]); tangent[valid]=velocity[valid,:2]/speed[valid,None]
            first=int(np.flatnonzero(valid)[0]); tangent[:first]=tangent[first]
            for i in range(first+1,len(t)):
                if not valid[i]: tangent[i]=tangent[i-1]
            cached=(t,target,tangent)
        assert np.allclose(t,cached[0],rtol=0,atol=1e-9)
        error=pos-cached[1]; lateral=-error[:,0]*cached[2][:,1]+error[:,1]*cached[2][:,0]
        along=error[:,0]*cached[2][:,0]+error[:,1]*cached[2][:,1]
        lat_bad=np.abs(lateral)>.05; z_bad=np.abs(error[:,2])>.04; bad=lat_bad|z_bad
        spatial=json.loads((folder/'spatial_metrics.json').read_text())
        assert np.isclose(np.mean(bad),spatial['corridor_violation_fraction_all_time'],atol=1e-12)
        failed=any(not g['within_tolerance'] for g in spatial['gates'])
        record={key:'' for key in corridor[0]}
        record.update(case='progressive_spiral',plant=row['plant'],predictor=row['predictor'],seed=row['seed'],
                      completed=True,corridor_violation=bool(bad.any()),gate_failed=failed,
                      both=bool(bad.any() and failed),lateral_violation=bool(lat_bad.any()),vertical_violation=bool(z_bad.any()))
        record.update(diagnostic_along_gt_10cm=bool((np.abs(along)>.1).any()),
                      first_violation_s=float(t[np.flatnonzero(bad)[0]]) if bad.any() else '',
                      max_lateral_cm=float(np.max(np.abs(lateral))*100),
                      max_vertical_cm=float(np.max(np.abs(error[:,2]))*100),
                      max_along_cm=float(np.max(np.abs(along))*100))
        for name,mask in [('startup',t<16),('active',(t>=16)&(t<=56)),('final',t>56)]:
            for kind,arr in [('corridor',bad),('lateral',lat_bad),('vertical',z_bad)]:
                record[f'{name}_{kind}']=bool(np.any(arr&mask))
        corridor.append(record)
    assert len(corridor)==240 and len(paired)==160
    write(OUT/'corridor_trials.csv',corridor)
    spec=importlib.util.spec_from_file_location('paper_figures_actual',ROOT/'scripts/rail_failure_figures.py')
    figs=importlib.util.module_from_spec(spec);spec.loader.exec_module(figs)
    figs.OUT=OUT; figs.NAMES['progressive_spiral']='Smooth spiral'
    original_read=figs.read_csv; original_path=figs.trial_path; original_load=figs.load_reference
    def read_redirect(path):
        if str(path).endswith('paired_by_phase.csv'): return read(OUT/'paired_by_phase.csv')
        if str(path).endswith('corridor_trials.csv'): return read(OUT/'corridor_trials.csv')
        return original_read(path)
    def path_redirect(case,plant,method,seed):
        if case != 'progressive_spiral': return original_path(case,plant,method,seed)
        return NEW/'trials/spiral_late_smooth'/plant/method/'shared/h10'/str(seed)/'spiral_late_smooth/plant_0'/str(seed)/'0'
    def load_redirect(meta):
        return ref if meta.get('name') == 'spiral_late_smooth' else original_load(meta)
    figs.read_csv=read_redirect;figs.trial_path=path_redirect;figs.load_reference=load_redirect
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size':7,'pdf.fonttype':42})
    choices={}
    for case,field in [('overlap_left','active_corridor'),('progressive_spiral','final_corridor')]:
        nominal=[r for r in corridor if r['case']==case and 'thibault_rov_provisional' in r['plant']]
        selected=[r for r in nominal if str(r[field]) == 'True'] or nominal
        chosen=sorted(selected,key=lambda r:(int(r['seed']),r['predictor']))[0]
        choices[case]={'seed':int(chosen['seed']),'predictor':chosen['predictor']}
    figs.diagnostic(choices);figs.figure1();figs.figure2(choices);figs.figure3()
    diagnostics_path=OUT/'trace_selection_and_values.json'
    diagnostics=json.loads(diagnostics_path.read_text())
    for item in diagnostics:
        if item['case']=='progressive_spiral':
            item['selection']='lowest nominal seed and predictor; no nominal final-corridor violation'
    diagnostics_path.write_text(json.dumps(diagnostics,indent=2)+'\n')
    table=[]
    for case in ('descent','combined','overlap_left','progressive_spiral'):
        for plant in sorted({r['plant'] for r in paired}):
            for comparison in ('shared_calibrated_minus_zero','shared_generic_minus_zero'):
                values=np.array([float(r['delta_m'])*1000 for r in paired if r['case']==case and r['plant']==plant and r['comparison']==comparison])
                assert len(values)==10
                table.append({'case':case,'plant':plant,'comparison':comparison,'n':len(values),
                    'median_mm':float(np.median(values)),'q25_mm':float(np.quantile(values,.25)),
                    'q75_mm':float(np.quantile(values,.75)),'zero_lower':int(np.sum(values>0))})
    write(OUT/'paired_summary.csv',table)
    summary={key:sum(str(r[key])=='True' for r in corridor) for key in ('corridor_violation','gate_failed','lateral_violation','vertical_violation','startup_corridor','active_corridor','final_corridor')}
    (OUT/'counts.json').write_text(json.dumps(summary,indent=2)+'\n')
    (OUT/'README.md').write_text('''# Material para redacción\n\nLa campaña contiene 180 episodios originales y 60 con la espiral suave tardía. Los predictores comparten pesos y horizonte de 2 s. Las semillas 17001–17010 se reutilizan entre condiciones y no representan plantas independientes. La ampliación es exploratoria.\n\nLas figuras son fig1_vehicle_atlas, fig2_paired_and_traces y fig3_tuning_horizon, en PDF y PNG. La profundidad 3D está exagerada visualmente ocho veces. En la figura 2 el descenso y combined comparten el intervalo 24–40 s. La espiral usa 16–56 s. La traza de espiral corresponde a la semilla nominal más baja y no fue elegida por fallo final. La figura 3 usa únicamente combined y la adaptación procede de un piloto separado.\n\ntrials_audited.csv contiene las trazas fuente y errores por ventana; paired_summary.csv resume diferencias emparejadas; corridor_trials.csv y counts.json contienen el corredor desde t=0 y las puertas. Una salida de corredor puede contarse en varias ventanas. La reconstrucción de la espiral utiliza explícitamente LateDescentSpiral, ya que los metadatos originales no serializan su clase.\n\nEl vehículo y la calibración son simulados y provisionales. No se han demostrado causalidad, equivalencia entre predictores ni resultados en hardware. Revisar los PDF en la maquetación y contrastar las cifras antes del manuscrito.\n''',encoding='utf8')
    print('240 checked; counts',summary,'figure trace selection',choices,flush=True)

if __name__ == '__main__': main()
