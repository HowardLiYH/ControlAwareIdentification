"""Float64 finite-horizon LQR and exact deterministic-moment calculations."""
import numpy as np

def vec(M): return np.asarray(M).reshape(-1,order='F')
def mat(v,n): return np.asarray(v).reshape(n,-1,order='F')

def restricted_basis(n=4,m=2):
    mask=np.ones((n,n+m),dtype=bool)
    mask[:2,2:n]=False; mask[2:,:2]=False
    return np.eye(n*(n+m))[:,mask.reshape(-1,order='F')]

def lqr(theta,Q,R,Qf,H,basis=None):
    """Signed u=Kx. If basis supplied, differentiate along each column."""
    n=theta.shape[0]; A=theta[:,:n]; B=theta[:,n:]
    Ks=[]; Ps=[Qf.copy()]; Ms=[]; dKs=[]
    if basis is not None:
        directions=np.array([mat(basis[:,j],n) for j in range(basis.shape[1])])
        dA=directions[:,:,:n]; dB=directions[:,:,n:]; dP=np.zeros((len(directions),n,n))
    P=Qf.copy()
    for _ in range(H):
        M=R+B.T@P@B; K=-np.linalg.solve(M,B.T@P@A); C=A+B@K
        if basis is not None:
            # Differentiate M K + B' P A = 0, then use the envelope for P.
            dM=dB.transpose(0,2,1)@P@B+B.T@dP@B+B.T@P@dB
            dN=dB.transpose(0,2,1)@P@A+B.T@dP@A+B.T@P@dA
            dK=-np.linalg.solve(M[None,:,:],dM@K+dN)
            E=dA+dB@K
            dP=C.T@dP@C+E.transpose(0,2,1)@P@C+C.T@P@E
            dKs.append(dK)
        P=Q+K.T@R@K+C.T@P@C
        Ks.append(K); Ps.append(P); Ms.append(M)
    return np.array(Ks[::-1]),np.array(Ps[::-1]),np.array(Ms[::-1]),(np.array(dKs[::-1]) if basis is not None else None)

def cost(theta,K,Q,R,Qf,X0,W,gradient=False):
    n=theta.shape[0]; A=theta[:,:n]; B=theta[:,n:]; X=X0.copy(); Xs=[X]; total=0.0
    for kt in K:
        total+=np.trace((Q+kt.T@R@kt)@X)
        C=A+B@kt; X=C@X@C.T+W; Xs.append(X)
    total+=np.trace(Qf@X)
    if not gradient: return float(total),np.array(Xs)
    P=Qf.copy(); grads=[]
    for t in range(len(K)-1,-1,-1):
        C=A+B@K[t]
        grads.append(2*(R@K[t]+B.T@P@C)@Xs[t])
        P=Q+K[t].T@R@K[t]+C.T@P@C
    return float(total),np.array(Xs),np.array(grads[::-1])

def teacher_objective(alpha,L,teacher,Q,R,Qf,H,X0,W):
    theta=mat(L@alpha,len(Q)); K,_,_,dK=lqr(theta,Q,R,Qf,H,L)
    value,_,gK=cost(teacher,K,Q,R,Qf,X0,W,True)
    return value,np.einsum('tmn,tdmn->d',gK,dK)

def task_geometry(theta,Q,R,Qf,H,X0,W):
    d=theta.size; K,P,M,dK=lqr(theta,Q,R,Qf,H,np.eye(d))
    j,X=cost(theta,K,Q,R,Qf,X0,W); G=np.zeros((d,d))
    for t in range(H):
        D=np.column_stack([vec(x) for x in dK[t]])
        G+=2*D.T@np.kron(X[t],M[t])@D
    return G,j,K,dK

def fit_ridge(Z,Y,lam,L=None,weights=None):
    n,N=Y.shape; p=Z.shape[0]
    if L is None and weights is None:
        return np.linalg.solve(Z@Z.T/N+lam*np.eye(p),(Y@Z.T/N).T).T
    if L is None: L=np.eye(n*p)
    D=np.vstack([np.kron(Z[:,i][None,:],np.eye(n))@L for i in range(N)])
    target=Y.T.reshape(-1)
    if weights is not None:
        sw=np.sqrt(weights.T.reshape(-1)); D=D*sw[:,None]; target=target*sw
    alpha=np.linalg.solve(D.T@D/N+lam*np.eye(L.shape[1]),D.T@target/N)
    return mat(L@alpha,n)

def vagram_weights(teacher,Y,Q,R,H):
    _,P,_,_=lqr(teacher,Q,R,Q,H)
    gradients=2*np.einsum('tij,jn->tin',P[1:],Y)
    weights=np.mean(gradients**2,axis=0)
    scale=float(weights.mean())
    if scale<=0: raise ValueError('zero value-gradient weight; no hidden epsilon')
    return weights/scale,scale

def rollout_objective(alpha,L,states,actions,horizon=3,lam=.01):
    n=states.shape[2]; theta=mat(L@alpha,n); A=theta[:,:n]; B=theta[:,n:]
    dirs=np.array([mat(L[:,j],n) for j in range(L.shape[1])]); dA=dirs[:,:,:n]; dB=dirs[:,:,n:]
    starts=actions.shape[1]-horizon+1
    pred=states[:,:starts].reshape(-1,n); jac=np.zeros((len(pred),len(alpha),n))
    loss=0.; grad=np.zeros(len(alpha)); count=0
    for j in range(horizon):
        u=actions[:,j:j+starts].reshape(-1,actions.shape[2]); target=states[:,j+1:j+1+starts].reshape(-1,n)
        jac=np.einsum('ij,bdj->bdi',A,jac)+np.einsum('dij,bj->bdi',dA,pred)+np.einsum('dij,bj->bdi',dB,u)
        pred=pred@A.T+u@B.T; err=pred-target
        loss+=np.sum(err**2); grad+=2*np.einsum('bi,bdi->d',err,jac); count+=len(pred)
    return float(loss/count+lam*(alpha@alpha)),grad/count+2*lam*alpha
