"""Repeat the scalar pilot. Fit angles separately. Retain all random controls."""
import sys,time
from geometry import *

def scalar(L,planes):
    """Vectorized analytic xx-yy and xy derivatives. Shapes k planes x n prompts."""
    k=len(planes)
    T=planes.transpose(0,2,1).reshape(-1,L.d)
    x,y=(T@L.W).reshape(k,2,-1).transpose(1,0,2)
    if not L.py: a,b=(T@L.U).reshape(k,2,-1).transpose(1,0,2)
    def project(v):
        v=v@L.V.T
        w=v*L.f2
        if L.py: return np.stack([(.5*(x*x-y*y))@w.T,(x*y)@w.T],-1)
        w=w*L.up
        h=v*L.f1
        return np.stack([(.5*(x*x-y*y))@w.T+(x*a-y*b)@h.T,(x*y)@w.T+(x*b+y*a)@h.T],-1)
    fixed=project(L.task/L.s)
    U=project(L.r/(L.d*L.s**2))
    m=dot(L.task,L.r)/L.s
    if L.py: dx=x[:,None]*L.f1;dy=y[:,None]*L.f1
    else:
        dx=x[:,None]*(L.f1*L.up)+a[:,None]*L.silu
        dy=y[:,None]*(L.f1*L.up)+b[:,None]*L.silu
    def out(D): return L.center(D.reshape(-1,D.shape[-1])@L.V).reshape(k,L.n,-1)
    X,Y=out(dx),out(dy)
    S=L.d*L.s**2
    tx,ty=dot(X,L.r)/S,dot(Y,L.r)/S
    mx,my=dot(X,L.task)/L.s,dot(Y,L.task)/L.s
    cat=lambda a,b:np.concatenate([a,b],axis=-1)
    U+=cat((dot(X,X)-dot(Y,Y))/2,dot(X,Y))/S
    full=fixed-cat(mx*tx-my*ty,mx*ty+my*tx)+m*(3*cat((tx*tx-ty*ty)/2,tx*ty)-U)
    return fixed,full

def minangle(f):
    return axis(np.pad(f.transpose(0,2,1)@f,((0,0),(1,0),(1,0))))

def contrast(L,axes,ix,h,fixed):
    a,b=axes.transpose(2,0,1)
    k=len(a); n=len(ix)
    q=np.stack([a+b,a-b,b-a,-a-b],0).reshape(-1,L.d)*h
    x=L.gate[ix]+(q@L.W)[:,None]
    if L.py: f=x*ndtr(x)
    else: f=x*expit(x)*(L.up[ix]+(q@L.U)[:,None])
    diff=f-L.base[ix]
    if fixed:
        # Eliminate the d-dimensional matrix multiply for a fixed denominator.
        change=dot(diff,(L.task[ix]/L.s[ix])@L.V.T)
    else:
        r=L.r[ix]+L.center(diff.reshape(-1,diff.shape[-1])@L.V).reshape(4*k,n,L.d)
        change=dot(L.task[ix],r)/L.scale(r)
    return np.sqrt(np.mean(four_mix(change.reshape(4,k,n,1)),axis=-1))

def run(m):
    start=time.time()
    L=Data(m).group('pilot')
    rng=np.random.default_rng(410)
    rand=np.stack([np.linalg.qr(rng.normal(size=(L.d,2)))[0] for _ in range(100)])
    rows=[]; summary=[]
    for split,fit in [('prefix',L.t<2),('even_odd',L.id%2==0),('odd_even',L.id%2==1)]:
        P,h,_=pca(L.x[fit])
        test=np.flatnonzero(~fit)
        planes=np.concatenate([P[None],rand])
        results=[[],[]]
        for j in range(0,101,8):
            Q=planes[j:j+8]
            for k,f in enumerate(scalar(L,Q)):
                phi=minangle(f[:,fit])
                A=Q@rotation(phi).transpose(2,0,1)
                if j==0:
                    approx=contrast(L,A[:1],test,h*.01,k==0)[0]/(.01*h)**2
                    exact=np.sqrt(np.mean((f[0,test,1]*np.cos(2*phi[0])-f[0,test,0]*np.sin(2*phi[0]))**2))
                    assert abs(approx-exact)<max(1e-8,1e-3*exact),(approx,exact)
                results[k].extend(contrast(L,A,test,h,k==0))
        for mode,s in zip(['fixed','intact'],results):
            rows.extend(dict(model=m,split=split,mode=mode,plane=i,rms=v) for i,v in enumerate(s))
            summary.append(dict(model=m,split=split,mode=mode,correct=int(L.base_acc[test].sum()),n=len(test),step=h,pca=s[0],random_median=np.median(s[1:]),random_ge=int(sum(np.array(s[1:])>=s[0]))))
            print(m,split,mode,round(s[0],6),summary[-1]['random_ge'],round(time.time()-start,1),flush=True)
    write_csv(m+'-pilot.csv',summary)
    write_csv(m+'-random.csv',rows)
if __name__=='__main__':
    for m in sys.argv[1:]:run(m)
