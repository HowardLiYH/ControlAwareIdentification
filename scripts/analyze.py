"""Reconstruct tables and figures exclusively from preserved development outputs."""
import csv,json,pathlib
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import t

ROOT=pathlib.Path(__file__).resolve().parents[1]; OUT=ROOT/'results/B2'
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'figure.dpi':130})
cases=[json.loads(p.read_text()) for p in sorted(OUT.glob('21010*_c*.json'))]
assert len(cases)==12
rows=[r for case in cases for r in case['rows']]; pert=[r for case in cases for r in case['perturbations']]
for r in rows:
    r['packed_coefficient_payload_bytes']=r['model_numeric_bytes']
    r['actual_dense_model_array_bytes']=192
assert len(rows)==144 and len(pert)==288
def csvwrite(name,data):
    with (OUT/name).open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(data[0])); writer.writeheader(); writer.writerows(data)
csvwrite('raw.csv',rows); csvwrite('geometry_perturbations.csv',pert)
methods=['B-Full','B-LS','B-Rollout','B-TaskAwareRef','B-DirectTeacher','B-Oracle']; seeds=sorted({r['seed'] for r in rows})
summary={}
for m in methods:
    s=[r for r in rows if r['method']==m]
    summary[m]={k:float(np.mean([r[k] for r in s])) for k in ['true_cost','normalized_regret','heldout_prediction_mse_vector','fit_cpu_seconds','synthesis_cpu_seconds']}
    summary[m]['max_normalized_regret']=max(r['normalized_regret'] for r in s)
    summary[m]['nonconverged_fits']=sum(not r['optimizer_all_converged'] for r in s)
    summary[m]['objective_calls']=sum(r['optimizer_calls'] for r in s)
contrasts={}
for m in ['B-Full','B-Rollout','B-TaskAwareRef','B-DirectTeacher']:
    effects=[]; all_diffs=[]
    for seed in seeds:
        own=[r for r in rows if r['seed']==seed and r['method']==m]; ref=[r for r in rows if r['seed']==seed and r['method']=='B-LS']
        diffs=[a['normalized_regret']-b['normalized_regret'] for a,b in zip(own,ref)]; all_diffs.extend(diffs); effects.append(float(np.mean(diffs)))
    mean=float(np.mean(effects)); half=float(t.ppf(.975,3)*np.std(effects,ddof=1)/2)
    contrasts[m]={'plant_effects':effects,'mean_normalized_cost_difference_vs_LS':mean,'descriptive_t95':[mean-half,mean+half],'favorable_conditions_out_of_24':sum(d<0 for d in all_diffs),'max_harm':max(all_diffs),'max_improvement':-min(all_diffs),'improvements_ge_0p05':sum(d<=-.05 for d in all_diffs)}
geometries=[a['geometry'] for c in cases for a in c['artifacts']]
geometry={
 'relative_G_error_mean':float(np.mean([g['relative_geometry_error'] for g in geometries])),
 'relative_G_error_max':max(g['relative_geometry_error'] for g in geometries),
 'true_gradient_norm_min':min(g['true_gradient_at_teacher_norm'] for g in geometries),
 'true_gradient_norm_max':max(g['true_gradient_at_teacher_norm'] for g in geometries),
 'negative_true_cost_changes':sum(r['true_signed_cost_change']<0 for r in pert),
 'perturbation_count':len(pert),
 'median_teacher_quadratic_relative_error_by_epsilon':{str(e):float(np.median([abs(r['plugin_quadratic']-r['teacher_actual_regret'])/max(abs(r['teacher_actual_regret']),1e-14) for r in pert if r['epsilon']==e])) for e in [.001,.01,.05,.2]}
}
ext=json.loads((OUT/'pendulum.json').read_text()); csvwrite('pendulum_raw.csv',ext['rows']); external={}
for m in ['local_linear','physics_features','source_linearization']:
    s=[r for r in ext['rows'] if r['method']==m]
    external[m]={'mean_realized_cost':float(np.mean([r['realized_cost'] for r in s])),'max_cost':max(r['realized_cost'] for r in s),'mean_prediction_mse':float(np.mean([r['heldout_prediction_mse_vector'] for r in s])),'saturation_steps':sum(r['saturation_steps'] for r in s),'excursion_steps':sum(r['excursion_steps'] for r in s),'speed_clip_steps':sum(r['speed_clip_steps'] for r in s),'max_abs_angle':max(r['max_abs_angle'] for r in s),'max_abs_speed':max(r['max_abs_speed'] for r in s),'episode_count':len(s),'data_tape_mean_costs':[float(np.mean([r['realized_cost'] for r in s if r['data_seed']==seed])) for seed in [210301,210302,210303,210304]]}
result={'label':'EXPLORATORY; four independent base plants, correlated conditions averaged within plant','linear':summary,'paired_contrasts':contrasts,'geometry':geometry,'external':external,'counts':{'conditions':12,'cost_conditions':24,'linear_rows':144,'independent_linear_plants':4,'external_episodes_per_method':80,'reporting_runs':0},'max_restricted_LS_oracle_headroom':summary['B-LS']['max_normalized_regret']}
(OUT/'summary.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result,indent=2))

fig,ax=plt.subplots(1,2,figsize=(10,3.8)); a=np.linspace(.75,1.3,350); w=np.array([10000/101,.5]); ac=(w@np.array([1.2,.8]))/w.sum()
ax[0].plot(a,(a-1.2)**2+(a-.8)**2); ax[0].axvline(1,color='k',ls='--'); ax[0].set(title='Analytic prediction error',xlabel='Tied coefficient a',ylabel='Squared vector error')
ax[1].plot(a,w[0]*(a-1.2)**2+w[1]*(a-.8)**2); ax[1].axvline(ac,color='k',ls='--'); ax[1].set(title='Analytic true control regret',xlabel='Tied coefficient a',ylabel='Unscaled cost units')
fig.suptitle('Derived fixture — not empirical evidence'); fig.tight_layout(); fig.savefig(OUT/'figures/analytic_fixture.png'); plt.close(fig)

fig,ax=plt.subplots(1,2,figsize=(11,4))
for m in methods[:-1]:
    x=[0,.08,.2]; y=[np.mean([r['normalized_regret'] for r in rows if r['method']==m and r['coupling']==c]) for c in x]
    ax[0].plot(x,y,'o-',label=m)
    s=summary[m]; bytes_=192 if m=='B-Full' else 128
    ax[1].scatter(bytes_,s['normalized_regret'],s=40)
    offset={'B-Rollout':(10,9),'B-TaskAwareRef':(10,-17)}.get(m,(5,3))
    ax[1].annotate(m,(bytes_,s['normalized_regret']),xytext=offset,textcoords='offset points',fontsize=8)
ax[0].axhline(.05,ls='--',color='gray',label='Declared headroom preference'); ax[0].set(xlabel='Off-block coupling norm',ylabel='Mean normalized true regret',title='Development, 4 base plants × 2 goals'); ax[0].legend(fontsize=7)
ax[1].set(xlabel='Potential packed coefficient payload (bytes)',ylabel='Mean normalized true regret',title='Capacity arithmetic; actual arrays all 192 bytes',xlim=(115,235),ylim=(0,.0057)); fig.tight_layout(); fig.savefig(OUT/'figures/baseline_costs.png'); plt.close(fig)

fig,ax=plt.subplots(1,3,figsize=(13,3.8))
for label,key in [('Prediction','prediction_spectrum'),('Teacher task','plugin_spectrum'),('True optimum task (oracle)','true_optimum_spectrum')]:
    values=np.median(np.array([g[key] for g in geometries]),axis=0)[::-1]; ax[0].semilogy(np.arange(1,25),np.maximum(values,1e-15),label=label)
ax[0].set(xlabel='Eigenvalue index',ylabel='Median eigenvalue (native scale)',title='Geometry spectra'); ax[0].legend(fontsize=7)
eps=[.001,.01,.05,.2]; ax[1].loglog(eps,[geometry['median_teacher_quadratic_relative_error_by_epsilon'][str(e)] for e in eps],'o-'); ax[1].set(xlabel='Perturbation norm',ylabel='Median relative error',title='Quadratic vs actual teacher regret')
ax[2].scatter([r['plugin_quadratic'] for r in pert],[r['true_signed_cost_change'] for r in pert],s=7,alpha=.4); ax[2].axhline(0,color='gray'); ax[2].set(xlabel='Nonnegative plug-in quadratic',ylabel='Signed true cost change',title='Estimated anchor is not true optimum')
fig.tight_layout(); fig.savefig(OUT/'figures/geometry.png'); plt.close(fig)

fig,ax=plt.subplots(figsize=(7,4)); pairs=[]
for c in cases:
    for a in c['artifacts']:
        pairs.append((c['coupling'],np.linalg.norm(np.array(a['models']['B-DirectTeacher'])-np.array(a['models']['B-LS']))))
ax.scatter([p[0] for p in pairs],[p[1] for p in pairs]); ax.set(xlabel='Off-block coupling norm',ylabel='Frobenius distance',title='Restricted LS vs direct-teacher best-found model\nDevelopment; direct fit not certified global optimum'); fig.tight_layout(); fig.savefig(OUT/'figures/model_distance.png'); plt.close(fig)

fig,ax=plt.subplots(figsize=(8,4))
for name,vals in external.items(): ax.plot(range(1,5),vals['data_tape_mean_costs'],'o-',label=name)
ax.set(xlabel='Development data-tape index',ylabel='Mean native stage + terminal cost',title='Gymnasium Pendulum near upright, 20 paired starts/tape'); ax.legend(); fig.tight_layout(); fig.savefig(OUT/'figures/pendulum.png'); plt.close(fig)

table=['# Complete development baseline summary','',result['label'],'','Costs are dimensionless expected finite-horizon quadratic costs; prediction error is squared Euclidean state error per transition. Means average all 24 conditions, equally weighting each of four base plants.','', '| Method | Mean true cost | Mean normalized regret | Max normalized regret | Prediction MSE | Mean fit CPU (s) | Nonconverged fits |','|---|---:|---:|---:|---:|---:|---:|']
for m,s in summary.items(): table.append(f"| {m} | {s['true_cost']:.9f} | {s['normalized_regret']:.9f} | {s['max_normalized_regret']:.9f} | {s['heldout_prediction_mse_vector']:.9f} | {s['fit_cpu_seconds']:.6f} | {s['nonconverged_fits']} |")
table+=['','See raw.csv for every unit/goal/condition, optimizer histories in condition JSON files, and summary.json for base-plant paired differences and descriptive intervals. The oracle is evaluator-only. Per-arm fit CPU for teacher-using arms excludes the separately recorded full-teacher fit; add teacher_fit_cpu_extra in raw.csv.']
(ROOT/'research/baseline_feasibility.md').write_text('\n'.join(table)+'\n')
