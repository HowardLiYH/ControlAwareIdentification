"""Learner interface: all inputs are common training data, costs, and fixed priors."""
import time
import numpy as np
from scipy.optimize import minimize
from .numerics import fit_ridge,restricted_basis,vec,mat,vagram_weights,rollout_objective,teacher_objective

class Limit(Exception): pass

def bounded_opt(fun,starts,L,caps):
    # Count all analytic objective/gradient evaluations, including the starts.
    all_runs=[]; best=None
    full_indices=np.argmax(L,axis=0); bounds=[(-2.,2.) if i<16 else (-3.,3.) for i in full_indices]
    for start,cap in zip(starts,caps):
        history=[]; local_best=None
        def wrapped(a):
            nonlocal local_best,best
            if len(history)>=cap: raise Limit()
            value,g=fun(a); finite=np.isfinite(value) and np.all(np.isfinite(g))
            history.append({'call':len(history)+1,'objective':float(value),'gradient_norm':float(np.linalg.norm(g)),'finite':bool(finite)})
            if not finite: raise FloatingPointError('nonfinite objective/gradient')
            item=(float(value),a.copy())
            if local_best is None or value<local_best[0]: local_best=item
            if best is None or value<best[0]: best=item
            return value,g
        status='unknown'; success=False
        try:
            result=minimize(wrapped,np.clip(start,np.array(bounds)[:,0],np.array(bounds)[:,1]),jac=True,method='L-BFGS-B',bounds=bounds,options={'maxiter':cap,'maxfun':cap,'ftol':1e-12,'gtol':1e-7,'maxls':20})
            status=str(result.message); success=bool(result.success)
        except Limit: status='objective_call_cap'
        except (FloatingPointError,np.linalg.LinAlgError) as err: status=type(err).__name__+': '+str(err)
        all_runs.append({'calls':len(history),'status':status,'success':success,'best_objective':None if local_best is None else local_best[0],'history':history})
    if best is None: raise RuntimeError('all optimizer evaluations failed')
    return best[1],all_runs

def fit_all(data,Q,cfg):
    """Returns learned states only. No evaluator plant/held-out inputs accepted."""
    Z,Y=data['Z'],data['Y']; L=restricted_basis(); R=np.eye(2); H=cfg['horizon']; lam=cfg['ridge']
    arms={}; info={}
    def timed(name,fn):
        t=time.process_time(); model,meta=fn(); arms[name]=model
        info[name]={'fit_cpu_seconds':time.process_time()-t,**meta}
    timed('B-Full',lambda:(fit_ridge(Z,Y,lam),{'teacher_used':False,'coefficients':24}))
    teacher=arms['B-Full'].copy()
    timed('B-LS',lambda:(fit_ridge(Z,Y,lam,L),{'teacher_used':False,'coefficients':16}))
    def roll():
        a,attempts=bounded_opt(lambda a:rollout_objective(a,L,data['states'],data['actions'],cfg['rollout_horizon'],lam),[L.T@vec(arms['B-LS'])],L,[cfg['rollout_cap']])
        return mat(L@a,4),{'attempts':attempts,'teacher_used':False,'coefficients':16}
    timed('B-Rollout',roll)
    def task():
        w,scale=vagram_weights(teacher,Y,Q,R,H)
        return fit_ridge(Z,Y,lam,L,w),{'teacher_used':True,'coefficients':16,'weight_mean_before_normalization':scale,'weight_min':float(w.min()),'weight_max':float(w.max())}
    timed('B-TaskAwareRef',task)
    def direct():
        starts=[L.T@vec(arms['B-LS']),L.T@vec(teacher)]
        a,attempts=bounded_opt(lambda a:teacher_objective(a,L,teacher,Q,R,Q,H,np.eye(4),.01*np.eye(4)),starts,L,[cfg['direct_calls_per_start']]*2)
        return mat(L@a,4),{'attempts':attempts,'teacher_used':True,'coefficients':16,'best_found_only':True}
    timed('B-DirectTeacher',direct)
    return arms,info
