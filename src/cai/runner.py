import argparse,hashlib,json,pathlib,platform,resource,time
import numpy as np
from .data import plant,tape,rng
from .numerics import *
from .fit import fit_all

ROOT=pathlib.Path(__file__).resolve().parents[2]
OUT=ROOT/'results/B2'
def sha(p): return hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()
def save_json(p,data): pathlib.Path(p).write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')

def condition(seed,coupling,cfg):
    start=time.process_time(); true=plant(seed,coupling); data=tape(true,seed,1); held=tape(true,seed,2); rows=[]; diagnostics=[]; artifacts=[]
    Qs=[np.diag(g) for g in cfg['goals']]; R=np.eye(2); X0=np.eye(4); W=.01*np.eye(4); L=restricted_basis(); H=cfg['horizon']
    for goal,Q in enumerate(Qs):
        learned,fitinfo=fit_all(data,Q,cfg)
        teacher=learned['B-Full']; Kstar,_,_,_=lqr(true,Q,R,Q,H); Jstar=cost(true,Kstar,Q,R,Q,X0,W)[0]
        G,jteacher,Kteacher,dK=task_geometry(teacher,Q,R,Q,H,X0,W)
        Gtrue,_,_,_=task_geometry(true,Q,R,Q,H,X0,W)
        janchor,_,gradK=cost(true,Kteacher,Q,R,Q,X0,W,True)
        truegradient=np.einsum('tmn,tdmn->d',gradK,dK)
        Gpred=np.kron(data['Z']@data['Z'].T/data['Y'].shape[1],np.eye(4))
        eig,V=np.linalg.eigh(G); eigtrue,Vtrue=np.linalg.eigh(Gtrue)
        angles=np.arccos(np.clip(np.linalg.svd(V[:,-3:].T@Vtrue[:,-3:],compute_uv=False),0,1))
        geometry={'goal':goal,'plugin_spectrum':eig.tolist(),'true_optimum_spectrum':eigtrue.tolist(),'prediction_spectrum':np.linalg.eigvalsh(Gpred).tolist(),'relative_geometry_error':float(np.linalg.norm(G-Gtrue)/np.linalg.norm(Gtrue)),'top3_principal_angles_radians':angles.tolist(),'true_gradient_at_teacher_norm':float(np.linalg.norm(truegradient)),'teacher_true_regret':janchor-Jstar,'teacher_parameter_error':float(np.linalg.norm(teacher-true))}
        for name,model in {**learned,'B-Oracle':true}.items():
            t=time.process_time(); K,_,_,_=lqr(model,Q,R,Q,H); synth=time.process_time()-t
            jt,_=cost(true,K,Q,R,Q,X0,W); je,_=cost(teacher,K,Q,R,Q,X0,W)
            pred=float(np.sum((model@held['Z']-held['Y'])**2)/held['Y'].shape[1]); err=vec(model-teacher)
            meta=fitinfo.get(name,{'fit_cpu_seconds':0.,'coefficients':24,'teacher_used':False})
            rows.append({'seed':seed,'coupling':coupling,'goal':goal,'method':name,'true_cost':jt,'oracle_cost':Jstar,'regret':jt-Jstar,'normalized_regret':(jt-Jstar)/max(Jstar,1e-8),'teacher_cost':je,'teacher_true_cost_gap':je-jt,'heldout_prediction_mse_vector':pred,'fit_cpu_seconds':meta['fit_cpu_seconds'],'synthesis_cpu_seconds':synth,'coefficients':meta['coefficients'],'model_numeric_bytes':meta['coefficients']*8,'controller_numeric_bytes':K.nbytes,'teacher_used':meta['teacher_used'],'teacher_extra_numeric_bytes':teacher.nbytes if meta['teacher_used'] else 0,'teacher_fit_cpu_extra':fitinfo['B-Full']['fit_cpu_seconds'] if meta['teacher_used'] else 0,'optimizer_calls':sum(a['calls'] for a in meta.get('attempts',[])),'optimizer_all_converged':all(a['success'] for a in meta.get('attempts',[])),'distance_from_teacher':float(np.linalg.norm(err)),'plugin_predicted_teacher_regret':float(.5*err@G@err),'realized_teacher_regret':je-jteacher})
        directions=rng(seed,3).normal(size=(cfg['geometry_directions'],16))
        for d,direction in enumerate(directions):
            direction=L@(direction/np.linalg.norm(direction))
            for eps in cfg['geometry_eps']:
                delta=eps*direction; Kp=lqr(teacher+mat(delta,4),Q,R,Q,H)[0]; Km=lqr(teacher-mat(delta,4),Q,R,Q,H)[0]
                jplug=cost(teacher,Kp,Q,R,Q,X0,W)[0]; jt=cost(true,Kp,Q,R,Q,X0,W)[0]; jtm=cost(true,Km,Q,R,Q,X0,W)[0]
                quad=float(.5*delta@G@delta); linear=float(truegradient@delta)
                diagnostics.append({'seed':seed,'coupling':coupling,'goal':goal,'direction':d,'epsilon':eps,'plugin_quadratic':quad,'teacher_actual_regret':jplug-jteacher,'true_signed_cost_change':jt-janchor,'true_first_order':linear,'true_actual_regret':jt-Jstar,'anchor_true_regret':janchor-Jstar,'true_central_second_order':(jt+jtm-2*janchor)/2})
        artifacts.append({'goal':goal,'models':{name:model.tolist() for name,model in learned.items()},'fit_info':fitinfo,'geometry':geometry,'plugin_G':G.tolist(),'prediction_G':Gpred.tolist(),'true_optimum_G':Gtrue.tolist()})
    A=true[:,:4]; B=true[:,4:]; controllability=np.column_stack([np.linalg.matrix_power(A,k)@B for k in range(4)])
    filename=f'{seed}_c{str(coupling).replace(".","p")}'
    np.savez_compressed(OUT/f'{filename}_tapes.npz',true_evaluator_only=true,**{f'train_{k}':v for k,v in data.items()},**{f'heldout_{k}':v for k,v in held.items()})
    result={'seed':seed,'coupling':coupling,'rows':rows,'perturbations':diagnostics,'artifacts':artifacts,'cpu_seconds':time.process_time()-start,'plant_norm':float(np.linalg.norm(A,2)),'design_rank':int(np.linalg.matrix_rank(data['Z'])),'design_condition':float(np.linalg.cond(data['Z']@data['Z'].T)),'controllability_singular_values':np.linalg.svd(controllability,compute_uv=False).tolist(),'config_sha256':sha(ROOT/'configs/development.json'),'tapes_sha256':sha(OUT/f'{filename}_tapes.npz'),'learner_training_tape_numeric_bytes':sum(v.nbytes for v in data.values()),'max_explicit_design_numeric_bytes':200*4*16*8,'status':'completed'}
    save_json(OUT/f'{filename}.json',result)
    return result

def main():
    p=argparse.ArgumentParser(); p.add_argument('mode',choices=['preflight','remaining']); args=p.parse_args(); cfg=json.loads((ROOT/'configs/development.json').read_text())
    cases=[(s,c) for s in cfg['plant_seeds'] for c in cfg['couplings']]
    if args.mode=='preflight':
        target=OUT/'210101_c0p0.json'
        if target.exists(): raise RuntimeError('preflight result already exists')
        result=condition(*cases[0],cfg)
        prior=sum(json.loads(l)['cpu_seconds'] for l in (OUT/'resource_ledger.jsonl').read_text().splitlines())
        gate=prior+result['cpu_seconds']+2*(11*result['cpu_seconds']+60+30)+300
        preflight={'first_condition_cpu':result['cpu_seconds'],'charged_before_process':prior,'conservative_bound':gate,'cap':1800,'passed':gate<=1800,'comparison_results_not_printed':True}
        save_json(OUT/'preflight.json',preflight); print(json.dumps(preflight))
        if gate>1800: raise SystemExit('Resource preflight failed')
    else:
        assert json.loads((OUT/'preflight.json').read_text())['passed']
        for seed,coupling in cases[1:]:
            target=OUT/f'{seed}_c{str(coupling).replace(".","p")}.json'
            if target.exists(): raise RuntimeError(f'refuse overwrite {target}')
            result=condition(seed,coupling,cfg); print(json.dumps({'completed_seed':seed,'coupling':coupling,'cpu_seconds':result['cpu_seconds']}),flush=True)

if __name__=='__main__': main()
