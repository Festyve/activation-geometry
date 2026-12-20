"""Synthetic checks for exact identifiability, arbitrary scalar rescaling, and derivative formulas."""
from geometry import *
from extract import models
from fulltest import objective
def classify(H):
    # Rows are (a,b,c) for each projected output component and context.
    _,s,V=np.linalg.svd(H,full_matrices=True)
    rank=np.sum(s>1e-10)
    if rank==0:return 'all'
    if rank==1:return 'many'
    if rank==3:return 'none'
    t,x,y=V[-1]
    return 'one' if abs(t)<np.hypot(x,y)-1e-10 else 'none'

def synthetic():
    rng=np.random.default_rng(19)
    hist=[]
    for k in range(100):
        t=rng.uniform(-np.pi,np.pi)
        Q=rotation(t)
        e=np.eye(9)
        y,u,v=e[:3]; yy=y[None];du=u[None];dv=v[None]
        p,q=rng.normal(size=2);r=rng.normal(size=3);scale=np.exp(rng.normal())
        for name,M,label in [('free',np.zeros((2,2,2)),'all'),('round',[np.eye(2)],'many'),
                  ('axes',[np.diag([1,0]),np.diag([0,1])],'one'),
                  ('oblique',[np.diag([1,0]),np.array([[1,1],[1,1]])],'one'),
                  ('parallel_only',[np.diag([1,0]),np.array([[0,1],[1,0]])],'none'),
                  ('mixed',[np.diag([1,-1]),np.array([[0,1],[1,0]])],'none'),
                  ('rank3',[np.eye(2),np.diag([1,-1]),np.array([[0,1],[1,0]])],'none')]:
            A=Q.T@np.array(M)@Q
            H=np.array([np.pad(z,(3,6-len(z))) for z in [A[:,0,0],A[:,0,1],A[:,1,1]]])
            pert=scale*(H+np.array([2*p*u,p*v+q*u,2*q*v])+r[:,None]*y)
            B=frame(yy*scale,scale*(du+p*y),scale*(dv+q*y))
            est=np.vstack([perp(z[None],B) for z in pert])/scale
            a,b,c=est
            res=classify(np.stack([.5*(a+c),.5*(a-c),b],axis=1))
            assert res==label and np.max(abs(est-H))<1e-10
            hist.append(np.max(abs(est-H)))
    c=rng.normal(size=(4,100,15))
    assert np.max(abs(four_res(c)-four_res(c*np.exp(rng.normal(size=(4,100,1))))))<1e-12
    print('700 synthetic classifications, max scaled error',max(hist))
    return max(hist)

def verify(m):
    data=Data(m)
    rows=[]
    for side in [0,1]:
        v=data.data;id=v['pairs_id'];tt=v['pairs_template']
        P,h,_=pca(v['pairs_x'][(id%2==side)&(tt<2)])
        test=(id%2!=side)&(tt>=2)
        L=data.group('pairs',test)
        A=L.W.T@P
        # Isolated directions, separated from all other nonzero gate rows.
        ang=np.arctan2(A[:,1],A[:,0])%np.pi
        s=np.argsort(ang);a=ang[s]
        gap=np.empty_like(a)
        gap[s]=np.minimum(np.diff(np.r_[a[-1]-np.pi,a]),np.diff(np.r_[a,a[0]+np.pi]))
        out=mag(L.center(L.V)*L.gamma).ravel()
        use=(gap>1e-5)&(mag(A).ravel()>1e-5)&(out>1e-5)
        if not L.py:
            B=L.U.T@P
            use &= (np.abs(A[:,0]*B[:,1]-B[:,0]*A[:,1])>1e-6)
        # Check at least three explicit centered output vectors.
        ix=np.where(use)[0][:3]
        assert len(ix)==3 and np.min(mag(L.logit(L.center(L.V[ix]))))>1e-9
        F,J,err=L.fields(P)
        G=F['projected'].mean(0)
        w=np.linalg.eigvalsh(G)
        ratio=w[0]/w[-1]
        assert ratio>1e-8
        # Projection and oblique lower bound checks for many random direction pairs.
        alpha,beta=np.random.default_rng(7).uniform(0,2*np.pi,(2,5000))
        q=np.stack([np.cos(alpha-beta),np.cos(alpha+beta),np.sin(alpha+beta)],axis=1)
        loss=np.sum((q@G)*q,axis=1)
        assert np.min(loss)>=lower(G)*(1-1e-9)
        rows.append(dict(model=m,split=side,isolated_candidates=use.sum(),examples=' '.join(map(str,ix)),
            min_eig_over_max=ratio,scale_error=err,lower=np.sqrt(lower(G)),random_axes=np.sqrt(np.mean(np.diag(G)[1:]))))
    print(m,[(int(r['isolated_candidates']),float(r['min_eig_over_max'])) for r in rows],flush=True)
    return rows
if __name__=='__main__':
    err=synthetic()
    rows=sum([verify(m) for m in models],[])
    write_csv('certificates.csv',rows)
    for m in models:
        a=np.genfromtxt(OUT/(m+'-checks.csv'),delimiter=',',names=True,encoding='utf8',dtype=None)
        for k in ['local_ratio_invariant','local_ratio_intact_fd','local_ratio_fixed_fd']:
            assert np.max(abs(a[k]-1))<.005
    print('All checks passed.')
