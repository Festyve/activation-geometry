"""Exploratory checks. Full vocabulary local energy, held-out prompts.
Whitening changes intervention lengths. It is a sensitivity analysis, not a matched basis contest."""
from primary import *
from extract import models
def change_metric(G,T):
    # Map each quadratic form H to T^T H T via its 3 components.
    R=[]
    for H in [np.eye(2),np.diag([1.,-1.]),np.array([[0.,1.],[1.,0.]])]:
        A=T.T@H@T
        R.append([np.trace(A)/2,(A[0,0]-A[1,1])/2,A[0,1]])
    R=np.array(R)
    return R.T@G@R
def measure(m):
    start=time.time()
    obj=Data(m)
    logs=[]
    rng=np.random.default_rng(340)
    for side in (0,1):
        a=obj.data
        ids=a['pairs_id'];tt=a['pairs_template']
        tr=np.flatnonzero((ids%2==side)&(tt<2))
        te=np.flatnonzero((ids%2!=side)&(tt>=2))
        Q,h,_=pca(a['pairs_x'][tr])
        L=obj.group('pairs',np.r_[tr,te])
        X=L.x[:len(tr)].reshape(2,-1,L.d)
        def record(group,k,G,J,H,plane,dose=1):
            j=J.mean(0)
            e,V=np.linalg.eigh(j)
            jac=np.arctan2(V[1,1],V[0,1])
            T=(V/np.sqrt(e))@V.T*np.sqrt(np.mean(e))
            for style,B in [('unit',np.eye(2)),('equal_tangent',T)]:
                train=change_metric(G.mean(0),B)
                test=change_metric(H.mean(0),B)
                angle=axis(train)
                logs.append(dict(model=m,side=side,group=group,plane=plane,seed=k,metric=style,
                    j_ratio=np.sqrt(e[1]/e[0]),calibrated_dose=dose,
                    fit_ratio=np.sqrt(energy(test,angle)/rng_mean(test)),
                    jac_ratio=np.sqrt(energy(test,jac)/rng_mean(test)) if style=='unit' else np.nan,
                    oracle_ratio=np.sqrt(energy(test,axis(test))/rng_mean(test)),
                    angle_shift=angle_difference(angle,axis(test)),
                    jac_diff=angle_difference(angle,jac) if style=='unit' else np.nan,
                    lower_ratio=np.sqrt(lower(test)/rng_mean(test)),
                    fit_strength=np.sqrt(energy(test,angle))*dose**2,
                    ref_strength=np.sqrt(rng_mean(test))*dose**2))
        F,J,_=L.fields(Q)
        n=len(tr);G=F['projected']
        record('pairs',0,G[:n],J[:n],G[n:],'pca')
        for name in ['months','digits','pilot']:
            M=obj.group(name)
            H=M.fields(Q)[0]['projected']
            record(name,0,G[:n],J[:n],H,'pca')
        for name,x in [('template_removed',X-X.mean(1,keepdims=True)),('item_means',X.mean(0))]:
            P=pca(x.reshape(-1,L.d))[0]
            H,j,_=L.fields(P)
            record('pairs',0,H['projected'][:n],j[:n],H['projected'][n:],name)
        # Compare to orthonormal random planes with first-order power matched
        # by one scalar dose. Subsample to keep this feasible on CPU.
        itr=np.sort(rng.choice(tr,24,replace=False));ite=np.sort(rng.choice(te,24,replace=False))
        M=obj.group('pairs',np.r_[itr,ite])
        ref=0
        for k in range(13):
            P=Q if not k else np.linalg.qr(rng.normal(size=Q.shape))[0]
            H,j,_=M.fields(P);z=H['projected']
            power=np.trace(j[:24].mean(0))
            if k==0:ref=power
            record('subset',k,z[:24],j[:24],z[24:],'pca' if not k else 'random',np.sqrt(ref/power))
        print(m,side,'elapsed',round(time.time()-start,1),flush=True)
    write_csv(m+'-controls.csv',logs)
if __name__=='__main__':
    for m in models:measure(m)
