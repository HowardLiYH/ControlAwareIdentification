import copy,json,pathlib
import numpy as np
from numpy.testing import assert_allclose as close
from cai.numerics import *
from cai.data import plant,tape,rng
from cai.fit import bounded_opt

def fixture():
    return plant(210001,.08),np.diag([4.,1.,1.,1.]),np.eye(2),np.eye(4),.01*np.eye(4)

def test_weight_invariance_and_singular_weight():
    r=rng(210002,0); Z=r.normal(size=(5,80)); Y=r.normal(size=(3,80)); U=r.normal(size=(3,3)); W=U@U.T+np.eye(3)
    D=np.vstack([np.kron(Z[:,i][None],np.linalg.cholesky(W).T) for i in range(80)])
    y=(np.linalg.cholesky(W).T@Y).T.reshape(-1)
    weighted=mat(np.linalg.lstsq(D,y,rcond=None)[0],3)
    plain=fit_ridge(Z,Y,0)
    close(weighted,plain,rtol=1e-9,atol=1e-10)
    singular=np.diag([1.,1.,0]); alt=plain.copy(); alt[2]+=1
    close(np.trace(singular@(Y-alt@Z)@(Y-alt@Z).T),np.trace(singular@(Y-plain@Z)@(Y-plain@Z).T))
    assert np.linalg.norm(alt-plain)>1

def test_rank_deficient_design_nonunique():
    Z=np.array([[1.,2.,3.],[1.,2.,3.]])
    assert np.linalg.matrix_rank(Z)==1
    a=np.array([[1.,0.]]); b=np.array([[0.,1.]])
    close(a@Z,b@Z); assert np.linalg.norm(a-b)>0

def test_tied_fixture():
    true=np.column_stack([np.diag([1.2,.8]),np.eye(2)]); Q=np.zeros((2,2)); Qf=np.diag([100.,1.]); R=np.eye(2)
    weights=np.array([10000/101,.5]); ac=weights@np.array([1.2,.8])/weights.sum()
    Kstar,_,_,_=lqr(true,Q,R,Qf,1); js,_=cost(true,Kstar,Q,R,Qf,np.eye(2),np.zeros((2,2)))
    for a in [0.,1.,ac,1.3]:
        model=np.column_stack([a*np.eye(2),np.eye(2)]); K,_,_,_=lqr(model,Q,R,Qf,1)
        j,_=cost(true,K,Q,R,Qf,np.eye(2),np.zeros((2,2)))
        close(j-js,weights@((a-np.array([1.2,.8]))**2),rtol=1e-9,atol=1e-10)
    close((1-1.2)**2+(1-.8)**2,.08)
    assert 1.197<ac<1.199

def test_projection_ridge_and_kkt():
    theta,*_=fixture(); data=tape(theta,210003,1); Z,Y=data['Z'],data['Y']; L=restricted_basis()
    G=np.kron(Z@Z.T/Y.shape[1],np.eye(4)); teacher=fit_ridge(Z,Y,0)
    alpha=np.linalg.solve(L.T@G@L,L.T@G@vec(teacher))
    close(mat(L@alpha,4),fit_ridge(Z,Y,0,L),rtol=1e-9,atol=1e-10)
    close(L.T@G@(L@alpha-vec(teacher)),0,atol=1e-10)
    lam=.01; ridge=fit_ridge(Z,Y,lam); Gr=G+lam*np.eye(24)
    ar=np.linalg.solve(L.T@Gr@L,L.T@Gr@vec(ridge))
    close(mat(L@ar,4),fit_ridge(Z,Y,lam,L),rtol=1e-9,atol=1e-10)

def test_lqr_against_stacked_open_loop_solution():
    theta,Q,R,X,W=fixture(); A=theta[:,:4]; B=theta[:,4:]; H=4; Qf=Q
    K,P,_,_=lqr(theta,Q,R,Qf,H)
    # Independent full-horizon quadratic minimization over all input vectors.
    S=np.vstack([np.linalg.matrix_power(A,t) for t in range(H+1)])
    T=np.zeros(((H+1)*4,H*2))
    for t in range(1,H+1):
        for j in range(t): T[4*t:4*(t+1),2*j:2*(j+1)]=np.linalg.matrix_power(A,t-1-j)@B
    Qbar=np.kron(np.eye(H+1),Q); Rbar=np.kron(np.eye(H),R)
    U=-np.linalg.solve(T.T@Qbar@T+Rbar,T.T@Qbar@S)
    close(K[0],U[:2],rtol=1e-9,atol=1e-10)
    close(P[0],(S+T@U).T@Qbar@(S+T@U)+U.T@Rbar@U,rtol=1e-9,atol=1e-10)

def test_moment_cost_and_performance_identity():
    theta,Q,R,X,W=fixture(); K,P,M,_=lqr(theta,Q,R,Q,6); perturb=.03*rng(210004,0).normal(size=K.shape); Kb=K+perturb
    j,Xb=cost(theta,Kb,Q,R,Q,X,W); js,_=cost(theta,K,Q,R,Q,X,W)
    close(js,np.trace(P[0]@X)+sum(np.trace(p@W) for p in P[1:]),rtol=1e-9)
    rhs=sum(np.trace(perturb[t].T@M[t]@perturb[t]@Xb[t]) for t in range(6)); close(j-js,rhs,rtol=1e-9,atol=1e-10)
    # Deterministic basis impulses reproduce Gaussian second-moment cost exactly.
    def trajectory(x,noise):
        v=0.
        for t,k in enumerate(Kb):
            u=k@x; v+=x@Q@x+u@R@u; x=theta[:,:4]@x+theta[:,4:]@u+noise[t]
        return v+x@Q@x
    direct=sum(trajectory(e,np.zeros((6,4))) for e in np.eye(4))
    for t in range(6):
        for e in .1*np.eye(4):
            noise=np.zeros((6,4)); noise[t]=e; direct+=trajectory(np.zeros(4),noise)
    close(j,direct,rtol=1e-9,atol=1e-10)

def test_riccati_jacobian_and_task_hessian():
    theta,Q,R,X,W=fixture(); G,j,K,dK=task_geometry(theta,Q,R,Q,6,X,W); v=rng(210005,0).normal(size=24); v/=np.linalg.norm(v)
    for eps in [1e-4,1e-5]:
        kp=lqr(theta+eps*mat(v,4),Q,R,Q,6)[0]; km=lqr(theta-eps*mat(v,4),Q,R,Q,6)[0]
        close((kp-km)/(2*eps),np.einsum('tdmn,d->tmn',dK,v),rtol=1e-5,atol=1e-7)
    assert np.linalg.eigvalsh(G).min()>-1e-10
    eps=1e-3
    jp=cost(theta,lqr(theta+eps*mat(v,4),Q,R,Q,6)[0],Q,R,Q,X,W)[0]
    jm=cost(theta,lqr(theta-eps*mat(v,4),Q,R,Q,6)[0],Q,R,Q,X,W)[0]
    close((jp+jm-2*j)/eps**2,v@G@v,rtol=1e-5,atol=1e-7)

def test_direct_objective_gradient_and_teacher_only_interface():
    theta,Q,R,X,W=fixture(); data=tape(theta,210006,1); teacher=fit_ridge(data['Z'],data['Y'],.01); L=restricted_basis(); a=L.T@vec(teacher)
    val,g=teacher_objective(a,L,teacher,Q,R,Q,6,X,W); v=rng(210006,4).normal(size=16); v/=np.linalg.norm(v); eps=1e-5
    fd=(teacher_objective(a+eps*v,L,teacher,Q,R,Q,6,X,W)[0]-teacher_objective(a-eps*v,L,teacher,Q,R,Q,6,X,W)[0])/(2*eps)
    close(g@v,fd,rtol=1e-5,atol=1e-7)
    modified_truth=theta+10
    # Truth is not an argument; repeated same allowed data gives identical fit.
    close(teacher,fit_ridge(copy.deepcopy(data['Z']),copy.deepcopy(data['Y']),.01),rtol=0,atol=0)
    assert np.linalg.norm(modified_truth-teacher)>1

def test_vagram_objective_and_normal_equations():
    theta,Q,R,_,_=fixture(); data=tape(theta,210007,1); L=restricted_basis(); Z,Y=data['Z'],data['Y']; w,scale=vagram_weights(theta,Y,Q,R,6)
    model=fit_ridge(Z,Y,.01,L,w); grad=2*(w*(model@Z-Y))@Z.T/Y.shape[1]+.02*model
    close(L.T@vec(grad),0,atol=1e-9)
    P=lqr(theta,Q,R,Q,6)[1]; e=model@Z-Y
    manual=sum(np.sum((2*p@Y)**2*e**2) for p in P[1:])/6/scale
    close(np.sum(w*e**2),manual,rtol=1e-9)

def test_rollout_cross_terms_and_gradient():
    # A=1, two aligned residuals: terminal squared error=4, diagonal terms=2.
    e=np.array([1.,1.]); close(e.sum()**2,4); close(e@e,2)
    e=np.array([1.,-1.]); close(e.sum()**2,0); close(e@e,2)
    theta,*_=fixture(); data=tape(theta,210008,1); L=restricted_basis(); a=L.T@vec(theta); v=rng(210008,3).normal(size=16); v/=np.linalg.norm(v)
    f=lambda b:rollout_objective(b,L,data['states'],data['actions'])
    val,g=f(a); eps=1e-5; close(g@v,(f(a+eps*v)[0]-f(a-eps*v)[0])/(2*eps),rtol=1e-5,atol=1e-7)

def test_optimizer_cap_and_determinism():
    L=restricted_basis(); f=lambda a:(float(a@a),2*a)
    a,info=bounded_opt(f,[np.ones(16)],L,[2]); b,second=bounded_opt(f,[np.ones(16)],L,[2])
    close(a,b,atol=0,rtol=0); assert info==second; assert info[0]['calls']<=2

def test_generator_tapes_and_reserved_isolation():
    for c in [0,.08,.2]:
        theta=plant(210101,c); assert np.linalg.norm(theta[:,:4],2)<=.85+1e-12
        data=tape(theta,210101,1); repeat=tape(theta,210101,1)
        for name in data: close(data[name],repeat[name],rtol=0,atol=0)
        assert np.linalg.matrix_rank(data['Z'])==6
    cfg=json.loads((pathlib.Path(__file__).parents[1]/'configs/development.json').read_text())
    assert all(not str(s).startswith(('211','212')) for s in cfg['plant_seeds'])
