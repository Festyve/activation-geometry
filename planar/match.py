"""Find candidate decoder-plane matches. Geometry only, no fitted behavioral scores.
Use first 2 templates for even-indexed stems as discovery inputs."""
from geometry import *
from safetensors.numpy import load_file
from itertools import combinations
import time
def seed(i):return load_file(str(ROOT/f'seed{i}'/'sae.safetensors'))
def acts(s,X):
    z=np.maximum(0,(X-s['b_dec'])@s['encoder.weight'].T+s['encoder.bias'])
    k=np.argpartition(-z,31,axis=-1)[:,:32]
    a=np.zeros_like(z)
    np.put_along_axis(a,k,np.take_along_axis(z,k,axis=1),axis=1)
    return a

def find(D,candidates,a,b,r,ab):
    # Shortlist by squared projection, then maximize smaller principal cosine.
    p=(a*a+b*b-2*r*a*b)/(1-r*r)
    j=np.argpartition(-p,11)[:12]
    ids=candidates[j]
    X=D[ids]
    i,k=np.triu_indices(len(j),1)
    c=(X[i]*X[k]).sum(1)
    # Whiten both non-orthogonal pairs. Rows refer to seed 0, columns to other seed.
    e=a[j]; f=(b[j]-r*e)/np.sqrt(1-r*r)
    norm=np.sqrt(np.maximum(1e-10,1-c*c))
    H=np.stack([e[i],(e[k]-c*e[i])/norm,f[i],(f[k]-c*f[i])/norm],1).reshape(-1,2,2)
    score=np.linalg.svd(H,compute_uv=False)[:,1]
    score[np.abs(c)>.5]=-1
    v=np.argmax(score)
    m,n=j[i[v]],j[k[v]]
    if abs(a[m])+abs(b[n])<abs(a[n])+abs(b[m]):m,n=n,m
    return int(candidates[m]),int(candidates[n]),float(score[v]),float(max(abs(a[m]),abs(b[n]))),float(min(abs(a[m]),abs(b[n])))
def main():
    obj=Data('pythia-160m')
    data=obj.data
    ix=(data['pairs_template']<2)&(data['pairs_id']%2==0)
    X=data['pairs_saeout'][ix].astype(np.float32)
    D=[];T=[];quality=[]
    for i in range(3):
        s=seed(i)
        A=acts(s,X)
        y=A@s['W_dec']+s['b_dec']
        fvu=float(sq(y-X).sum()/sq(X-X.mean(0)).sum())
        active=(A.reshape(2,48,-1).max(0)>0)
        ids=np.flatnonzero((active.sum(0)>=3)&(active.sum(0)<=40))
        D.append(unit(s['W_dec']));T.append(ids)
        quality.append(dict(seed=i,fvu=fvu,eligible=len(ids),active=int((A>0).any(axis=0).sum())))
        print(quality[-1],flush=True)
        if i==0:
            co=(A>0).astype(float)[:,ids]
            counts=co.T@co
            strength=np.mean(A[:,ids]**2,axis=0)
        del s
    R=D[0][T[0]]@D[0][T[0]].T
    C=[D[0][T[0]]@D[k].T for k in [1,2]]
    rows=[]
    for a,b in combinations(range(len(T[0])),2):
        if counts[a,b]<1 or abs(R[a,b])>.5:continue
        row=dict(u=int(T[0][a]),v=int(T[0][b]),cos=float(R[a,b]),count=int(counts[a,b]),power=float(np.sqrt(strength[a]*strength[b])))
        for i in [1,2]:
            c=C[i-1]
            vals=find(D[i],np.arange(len(D[i])),c[a],c[b],R[a,b],None)
            for key,val in zip(['u','v','plane','best','worst'],vals):row[key+str(i)]=val
        rows.append(row)
    rows.sort(key=lambda r:r['plane1'],reverse=True)
    write_csv('sae_quality.csv',quality); write_csv('sae_matches.csv',rows)
    print('pairs',len(rows),'seed 1 >=.85',sum(r['plane1']>=.85 for r in rows),
          'both',sum(min(r['plane1'],r['plane2'])>=.85 for r in rows),
          'and rotated in seed 1',sum(min(r['plane1'],r['plane2'])>=.85 and r['best1']<.94 for r in rows))
    for r in rows[:4]: print(r)
if __name__=='__main__': main()
