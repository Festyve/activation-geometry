"""Exploratory test. Use the same donor and total two-dimensional displacement
for every basis. Predict the joint intervention using only the two individual writes."""
from primary import *
from extract import models
from scipy.special import log_softmax

def delta(L,d):
    x=L.gate+d@L.W
    f=x*ndtr(x) if L.py else x*expit(x)*(L.up+d@L.U)
    return L.center((f-L.base)@L.V)

def run(m):
    obj=Data(m)
    rows=[]
    for side in [0,1]:
        ids=obj.data['pairs_id'];tt=obj.data['pairs_template']
        tr=np.flatnonzero((ids%2==side)&(tt<2));te=np.flatnonzero((ids%2!=side)&(tt>=2))
        M=obj.group('pairs',tr);L=obj.group('pairs',te)
        P,h,_=pca(M.x)
        F,J,err=M.fields(P)
        j=J.mean(0)
        angles={'fit':axis(F['projected'].mean(0)),'pca':0.,'jac':.5*np.arctan2(2*j[0,1],j[0,0]-j[1,1]),
                'fixed':axis(F['fixed'].mean(0)),'intact':axis(F['intact'].mean(0))}
        # Equally spaced orientations cover a full 90-degree period.
        angles.update({'angle'+str(i):i*np.pi/24 for i in range(1,12)})
        def score(r):return (r*L.gamma/L.scale(r)+obj.data.get('beta',0.))@L.R.T
        base=score(L.r)
        def kl(truth,pred):
            p=log_softmax(truth,axis=1)
            return (np.exp(p)*(p-log_softmax(pred,axis=1))).sum(1)
        rng=np.random.default_rng(739+side)
        for trial in range(4):
            # Random cyclic permutation on a shuffled list. No self-donors.
            perm=np.empty(48,dtype=int)
            a=rng.permutation(48);perm[a]=np.roll(a,1)
            ix=np.r_[perm,perm+48]
            assert (L.id[ix]!=L.id).all() and (L.t[ix]==L.t).all()
            d=((L.x[ix]-L.x)@P)@P.T
            actual=delta(L,d)
            y=score(L.r+actual)
            switched=(y.argmax(1)!=base.argmax(1))
            v={'unchanged':kl(y,base),'switched':switched,'distance':mag(d)[:,0]/h}
            for name,phi in angles.items():
                u=(P@rotation(phi))[:,:1]
                x=(d@u)@u.T
                a=delta(L,x); b=delta(L,d-x)
                pred=score(L.r+a+b)
                v[name]=kl(y,pred)
                v['bad_'+name]=(pred.argmax(1)!=y.argmax(1))
                v['raw_'+name]=kl(y,score(L.r+a)+score(L.r+b)-base)
                v['l2_'+name]=sq(L.logit(a+b-actual))/sq(L.logit(L.r))
            for prefix in ['','bad_','raw_','l2_']:
                v[prefix+'rot']=np.mean([v[prefix+q] for q in ['pca']+['angle'+str(i) for i in range(1,12)]],axis=0)
            for i in range(len(te)):
                row=dict(model=m,split=side,item=L.id[i],template=L.t[i],donor=L.id[ix[i]],trial=trial)
                row.update({k:float(t[i]) for k,t in v.items() if 'angle' not in k})
                rows.append(row)
    write_csv(m+'-donors.csv',rows)
    print(m,'KL nats and top1',[(k,round(np.mean([r[k] for r in rows]),7)) for k in ['unchanged','fit','pca','jac','rot','fixed','intact','switched','bad_fit','bad_pca','bad_jac','bad_rot']],flush=True)
if __name__=='__main__':
    for m in models:run(m)
