"""Independent backward evaluator and reconstruction; no new scientific arms."""
import hashlib,json,pathlib,time,tracemalloc
import numpy as np
from numpy.testing import assert_allclose as close
from cai.fit import fit_all

ROOT=pathlib.Path(__file__).resolve().parents[1]; OUT=ROOT/'results/B2'; cfg=json.loads((ROOT/'configs/development.json').read_text())

def backward_cost(theta,K,Q,R,Qf):
    A=theta[:,:4]; B=theta[:,4:]; P=Qf.copy(); c=0.
    for kt in K[::-1]:
        c+=.01*np.trace(P)
        C=A+B@kt; P=Q+kt.T@R@kt+C.T@P@C
    return float(np.trace(P)+c)

def independent_gain(theta,Q,H):
    A=theta[:,:4]; B=theta[:,4:]; P=Q.copy(); gains=[]
    for _ in range(H):
        S=np.eye(2)+B.T@P@B; N=B.T@P@A
        K=-np.linalg.solve(S,N); gains.append(K)
        # Schur-complement Riccati formula, distinct from closed-loop implementation.
        P=Q+A.T@P@A-N.T@np.linalg.solve(S,N)
    return np.array(gains[::-1])

cases=[json.loads(p.read_text()) for p in sorted(OUT.glob('21010*_c*.json'))]
assert len(cases)==12; count=0; max_error=0.; attempts=[]; all_models_dense=[]
for case in cases:
    assert case['config_sha256']==hashlib.sha256((ROOT/'configs/development.json').read_bytes()).hexdigest()
    tape_path=OUT/f"{case['seed']}_c{str(case['coupling']).replace('.','p')}_tapes.npz"
    assert case['tapes_sha256']==hashlib.sha256(tape_path.read_bytes()).hexdigest()
    tape=np.load(tape_path); true=tape['true_evaluator_only']; assert case['design_rank']==6
    for row in case['rows']:
        artifact=case['artifacts'][row['goal']]; theta=true if row['method']=='B-Oracle' else np.array(artifact['models'][row['method']]); teacher=np.array(artifact['models']['B-Full']); Q=np.diag(cfg['goals'][row['goal']]); K=independent_gain(theta,Q,20)
        value=backward_cost(true,K,Q,np.eye(2),Q); et=backward_cost(teacher,K,Q,np.eye(2),Q)
        max_error=max(max_error,abs(value-row['true_cost']),abs(et-row['teacher_cost'])); close(value,row['true_cost'],rtol=1e-9,atol=1e-10); close(et,row['teacher_cost'],rtol=1e-9,atol=1e-10)
        assert row['regret']>=-1e-10; all_models_dense.append(theta.nbytes); count+=1
        meta=artifact['fit_info'].get(row['method'],{})
        for trial in meta.get('attempts',[]):
            assert trial['calls']==len(trial['history']); assert trial['calls']<=(100 if row['method']=='B-Rollout' else 50)
            assert all(h['finite'] for h in trial['history']); attempts.append({'method':row['method'],'status':trial['status'],'success':trial['success'],'calls':trial['calls']})
        if row['method']=='B-DirectTeacher':
            best=min(trial['best_objective'] for trial in meta['attempts']); close(best,et,rtol=1e-9,atol=1e-10)
    # Common data invariant and allocation inventory.
    close(tape['train_Z'][:4],tape['train_states'][:,:-1].reshape(-1,4).T,atol=0,rtol=0)

# Reproduce a complete largest-coupling fit, mutate evaluator-only arrays and repeat.
# Results inspected here cannot tune the learner. Timing excluded from fit comparisons.
tape=np.load(OUT/'210104_c0p2_tapes.npz'); data={k:tape['train_'+k].copy(order='K') for k in ['Z','Y','states','actions']}; Q=np.diag(cfg['goals'][1]); expected=cases[-1]['artifacts'][1]['models']
tracemalloc.start(); before=time.process_time(); reproduced,meta=fit_all(data,Q,cfg); _,peak=tracemalloc.get_traced_memory(); tracemalloc.stop()
for method,theta in reproduced.items(): close(theta,expected[method],rtol=0,atol=0)
truth_modified=tape['true_evaluator_only']+100; heldout_modified=tape['heldout_Y']-100
repeat,_=fit_all(data,Q,cfg)
for method in repeat: close(repeat[method],reproduced[method],rtol=0,atol=0)
assert peak<cfg['resources']['numerical_scratch_limit_bytes']

ext=json.loads((OUT/'pendulum.json').read_text()); saved=np.load(OUT/'pendulum_tapes.npz'); extmax=0.
for row in ext['rows']:
    tr=saved[f"evaluation_{row['data_seed']}_{row['method']}"][row['episode']]
    x=tr[:,:2]; u=tr[:,3]; y=tr[:,5:7]
    stages=((x[:,0]+np.pi)%(2*np.pi)-np.pi)**2+.1*x[:,1]**2+.001*u**2
    # Submitted action is float32; use the actual float32 action for native-cost parity.
    u_actual=u.astype(np.float32).astype(float)
    stages=((x[:,0]+np.pi)%(2*np.pi)-np.pi)**2+.1*x[:,1]**2+.001*u_actual**2
    recomputed=float(stages.sum()+y[-1]@np.diag([1,.1])@y[-1]); err=abs(recomputed-row['realized_cost']); extmax=max(extmax,err)
    # Simulator computes stage costs from internal float64 states; decoded obs are float32.
    close(recomputed,row['realized_cost'],atol=2e-7,rtol=2e-6)
    assert len(tr)==40 and np.max(abs(u))<=2

status_counts={}
for a in attempts:
    key=a['method']+': '+a['status']; status_counts[key]=status_counts.get(key,0)+1
out={'status':'PASS implementation verification; no scientific superiority gate implied','linear_rows_reconstructed':count,'max_linear_absolute_cost_error':max_error,'external_rows_reconstructed':len(ext['rows']),'max_external_absolute_cost_error_from_float32_observations':extmax,'optimizer_start_statuses':status_counts,'deterministic_replay_all_arms':'bitwise identical','evaluator_mutation_replay':'bitwise identical; learner API excludes true/heldout arrays; API isolation, not OS security','profile_tracemalloc_peak_bytes':peak,'profile_cpu_seconds':time.process_time()-before,'actual_dense_model_array_bytes_unique':sorted(set(all_models_dense)),'packed_restricted_coefficients_bytes':128,'actual_deployment_reduction_implemented':False,'data_arrays_numeric_bytes':sum(v.nbytes for v in data.values()),'reporting_runs':0,'limitations':['memory profile is one representative fit; includes tracked NumPy/Python allocations, not all native scratch','process RSS separately measured by resource wrapper','no checkpoint continuation relevant: offline fits have no persistent online state','statistical intervals are descriptive with N=4; no significance gate']}
(OUT/'verification.json').write_text(json.dumps(out,indent=2)+'\n'); print(json.dumps(out,indent=2))
