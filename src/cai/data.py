import numpy as np

def rng(seed,domain): return np.random.default_rng(np.random.SeedSequence([seed,domain]))

def plant(seed,coupling):
    r=rng(seed,0); A=np.zeros((4,4))
    for s in [0,2]:
        block=r.normal(size=(2,2)); A[s:s+2,s:s+2]=.65*block/np.linalg.norm(block,2)
    cross=r.normal(size=(4,4)); cross[:2,:2]=0; cross[2:,2:]=0
    A+=coupling*cross/np.linalg.norm(cross,2)
    B=r.normal(size=(4,2))/2
    return np.column_stack([A,B])

def tape(theta,seed,domain,resets=20,steps=10):
    # Three subdomains keep reset/action/noise streams independent.
    ss=np.random.SeedSequence([seed,domain]).spawn(3)
    rx,ru,rw=[np.random.default_rng(s) for s in ss]
    n=theta.shape[0]; m=theta.shape[1]-n
    states=np.empty((resets,steps+1,n)); states[:,0]=rx.normal(size=(resets,n))
    actions=ru.uniform(-1,1,size=(resets,steps,m)); noise=rw.normal(scale=.1,size=(resets,steps,n))
    for t in range(steps): states[:,t+1]=np.column_stack([states[:,t],actions[:,t]])@theta.T+noise[:,t]
    Z=np.column_stack([states[:,:-1].reshape(-1,n),actions.reshape(-1,m)]).T
    Y=states[:,1:].reshape(-1,n).T
    return {'Z':Z,'Y':Y,'states':states,'actions':actions}
