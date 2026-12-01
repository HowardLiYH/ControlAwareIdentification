"""Maintained simulator development check; no custom simulator substitution."""
import hashlib,inspect,json,pathlib,time
import gymnasium as gym
import numpy as np
from gymnasium.envs.classic_control.pendulum import PendulumEnv
from .numerics import fit_ridge,lqr
from .data import rng

ROOT=pathlib.Path(__file__).resolve().parents[2]; OUT=ROOT/'results/B2'

def state(obs): return np.array([np.arctan2(float(obs[1]),float(obs[0])),float(obs[2])])

def verify_source():
    env=gym.make('Pendulum-v1',g=10.0); tests=[]
    for phi,omega,torque in [(.13,-.17,.4),(.1,7.99,20.),(-.1,-7.99,-20.),(3.13,.2,.1)]:
        env.reset(seed=210601); env.unwrapped.state=np.array([phi,omega]); obs,reward,_,_,_=env.step(np.array([torque]))
        u=np.clip(torque,-2,2); wn=np.clip(omega+.05*(15*np.sin(phi)+3*u),-8,8); pn=phi+.05*wn
        expected=np.array([np.cos(pn),np.sin(pn),wn]); expected_cost=((phi+np.pi)%(2*np.pi)-np.pi)**2+.1*omega**2+.001*u**2
        np.testing.assert_allclose(obs,expected,rtol=0,atol=2e-6); np.testing.assert_allclose(-reward,expected_cost,rtol=1e-12,atol=1e-12)
        tests.append({'input':[phi,omega,torque],'observation':obs.tolist(),'expected':expected.tolist(),'cost':float(-reward),'max_error':float(np.max(np.abs(obs-expected)))})
    obs,_=env.reset(seed=210602,options={'x_init':.15,'y_init':.2}); x=state(obs); assert abs(x[0])<=.15 and abs(x[1])<=.2
    env.close(); return tests

def collect(seed,resets=20,steps=5):
    env=gym.make('Pendulum-v1',g=10.0); r=rng(seed,1); Z=[]; Y=[]; max_abs=np.zeros(2); clips=0
    for episode in range(resets):
        obs,_=env.reset(seed=int(seed*100+episode),options={'x_init':.15,'y_init':.2}); x=state(obs)
        for _ in range(steps):
            u=float(r.uniform(-.5,.5)); obs,_,_,_,_=env.step(np.array([u],dtype=np.float32)); y=state(obs)
            Z.append([*x,u]); Y.append(y); max_abs=np.maximum(max_abs,np.abs(y)); clips+=int(abs(y[1])>=8); x=y
    env.close(); return np.array(Z).T,np.array(Y).T,{'max_abs_state':max_abs.tolist(),'speed_clip_steps':clips,'transitions':len(Z)}

def fit_physics(Z,Y):
    # Known dt and position kinematics; dynamic coefficients use observations only.
    features=np.vstack([np.sin(Z[0]),Z[1],Z[2]])
    c=np.linalg.lstsq(features.T,Y[1],rcond=None)[0]
    theta=np.array([[1+.05*c[0],.05*c[1],.05*c[2]],[c[0],c[1],c[2]]])
    return theta,c

def predict_physics(c,Z):
    w=c@np.vstack([np.sin(Z[0]),Z[1],Z[2]])
    return np.vstack([Z[0]+.05*w,w])

def run():
    cfg=json.loads((ROOT/'configs/development.json').read_text())['external']
    target=OUT/'pendulum.json'
    if target.exists(): raise RuntimeError('refuse overwrite external results')
    tests=verify_source(); source=pathlib.Path(inspect.getsourcefile(PendulumEnv)); rows=[]; fitted=[]; arrays={}; t0=time.process_time()
    for k,seed in enumerate(cfg['train_seeds']):
        Z,Y,trainmeta=collect(seed); Zh,Yh,heldmeta=collect(cfg['prediction_seeds'][k]); arrays[f'train_Z_{seed}']=Z; arrays[f'train_Y_{seed}']=Y; arrays[f'heldout_Z_{seed}']=Zh; arrays[f'heldout_Y_{seed}']=Yh
        ts=time.process_time(); linear=fit_ridge(Z,Y,1e-6); linear_cpu=time.process_time()-ts
        ts=time.process_time(); physics,c=fit_physics(Z,Y); physics_cpu=time.process_time()-ts
        # Evaluator-only named reference from pinned source. Not globally optimal.
        source_linear=np.array([[1+.05*.75,.05,.05*.15],[.75,1.,.15]])
        methods={'local_linear':linear,'physics_features':physics,'source_linearization':source_linear}
        fitted.append({'seed':seed,'local_linear':linear.tolist(),'physics_coefficients':c.tolist(),'physics_linearization':physics.tolist(),'local_fit_cpu':linear_cpu,'physics_fit_cpu':physics_cpu,'train':trainmeta,'heldout':heldmeta,'design_condition':float(np.linalg.cond(Z@Z.T)),'physics_condition':float(np.linalg.cond(np.vstack([np.sin(Z[0]),Z[1],Z[2]])))})
        for name,theta in methods.items():
            Q=np.diag([1.,.1]); R=np.array([[.001]]); H=cfg['horizon']; K=lqr(theta,Q,R,Q,H)[0]
            pred=predict_physics(c,Zh) if name=='physics_features' else theta@Zh
            mse=float(np.sum((pred-Yh)**2)/Yh.shape[1]); env=gym.make('Pendulum-v1',g=10.)
            trajectories=[]
            for episode in range(cfg['evaluation_resets']):
                eval_seed=int(cfg['evaluation_seeds'][k]*100+episode); obs,_=env.reset(seed=eval_seed,options={'x_init':.15,'y_init':.2}); x=state(obs); total=0.; saturations=0; excursions=0; speed_clips=0; max_abs=np.abs(x); trajectory=[]
                for t in range(H):
                    raw=float((K[t]@x)[0]); u=float(np.clip(raw,-2,2)); saturations+=int(abs(raw)>2)
                    obs,reward,terminated,truncated,_=env.step(np.array([u],dtype=np.float32)); y=state(obs)
                    assert not terminated and not truncated
                    total-=float(reward); max_abs=np.maximum(max_abs,np.abs(y)); excursions+=int(abs(y[0])>.3 or abs(y[1])>1.); speed_clips+=int(abs(y[1])>=8)
                    trajectory.append([*x,raw,u,-float(reward),*y]); x=y
                total+=float(x@Q@x); trajectories.append(trajectory)
                rows.append({'data_seed':seed,'episode':episode,'evaluation_seed':eval_seed,'method':name,'realized_cost':total,'saturation_steps':saturations,'excursion_steps':excursions,'speed_clip_steps':speed_clips,'max_abs_angle':float(max_abs[0]),'max_abs_speed':float(max_abs[1]),'heldout_prediction_mse_vector':mse,'horizon':H})
            arrays[f'evaluation_{seed}_{name}']=np.array(trajectories); env.close()
    np.savez_compressed(OUT/'pendulum_tapes.npz',**arrays)
    result={'status':'completed_development_only','gymnasium_version':gym.__version__,'pendulum_source_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),'source_module':'gymnasium/envs/classic_control/pendulum.py','source_url':'https://github.com/Farama-Foundation/Gymnasium/blob/v1.2.3/gymnasium/envs/classic_control/pendulum.py','source_parity_tests':tests,'fits':fitted,'rows':rows,'cpu_seconds':time.process_time()-t0,'config_sha256':hashlib.sha256((ROOT/'configs/development.json').read_bytes()).hexdigest(),'numeric_observations':'Gymnasium float32 decoded to float64; no access to env.state during fitting','scope':'near-upright, g=10, common saturation, source linearization is not nonlinear optimum'}
    target.write_text(json.dumps(result,indent=2)+'\n'); print(json.dumps({'status':result['status'],'cpu_seconds':result['cpu_seconds'],'rows':len(rows),'source_sha256':result['pendulum_source_sha256']}))

if __name__=='__main__': run()
